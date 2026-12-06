"""Publish canonical Sonata loss and validation JSON files as TensorBoard scalars."""

import argparse
from collections import defaultdict
import fcntl
import json
import math
from pathlib import Path
import struct
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.event_pb2 import Event, SessionLog
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from sonata_full_data import planned_epochs

RUN = Path('/data/datasets/sonata-v1/checkpoints/full/run')
LOSSES = {'loss': 'train/total_loss', 'mask_loss': 'train/mask_loss'}


def loss_values(row):
    values = {tag: row[field] for field, tag in LOSSES.items() if field in row}
    values['train/semantic_loss'] = row.get('semantic_loss', row['loss'] - row.get('mask_loss', 0.))
    if 'raw_mask_loss' in row:
        values['train/mask_loss_raw'] = row['raw_mask_loss']
    if 'raw_pair_loss' in row:
        values.update({'train/pair_loss_raw':row['raw_pair_loss'], 'train/pair_loss':row['pair_loss']})
    for key in ('visual_rank_loss', 'visual_rank_loss_raw', 'rgb_consistency_loss'):
        if key in row:
            values[f'train/{key}'] = row[key]
    for key in ('applied_mask_weight', 'separation_weight', 'similar_negative_scale',
                'relative_weight_shift', 'adaptive_strength', 'base_direct_share', 'base_propagated_share',
                'direct_relative_weight_shift', 'propagated_relative_weight_shift',
                'direct_sampled_share_before', 'direct_sampled_share_after',
                'propagated_sampled_share_before', 'propagated_sampled_share_after'):
        if key in row:
            values[f'weights/{key}'] = row[key]
    for group, rate in row.get('learning_rates', {}).items():
        values[f'lr/{group}'] = rate
    return values


def epoch_rows(run, start_epoch=None, *, inference=None):
    rows = {}
    if inference is None:
        for path in sorted(run.glob('train-epoch-*.json')):
            data = json.loads(path.read_text())
            if start_epoch is not None and data['epoch'] <= start_epoch:
                continue
            rows[data['epoch']] = (path.stat().st_mtime, loss_values(data))
    for path in sorted(run.glob('eval-epoch-*.json')):
        data = json.loads(path.read_text())
        epoch = data['epoch']
        if start_epoch is not None and epoch < start_epoch:
            continue
        _, values = rows.setdefault(epoch, (path.stat().st_mtime, {}))
        for key, domain in (('score','val'), ('boundary_score','val_boundary')):
            if inference is None:
                scores = data.get(key, {})
            else:
                field = 'inference_scores' if key == 'score' else 'inference_boundary_scores'
                scores = data.get(field, {}).get(inference, {})
            for vocabulary, groups in scores.items():
                for group, metrics in groups.items():
                    prefix = f'{domain}/ScanNet{vocabulary}' + ('/' + group if vocabulary == '200' else '')
                    for name in ('mIoU', 'mAcc'):
                        if metrics[name] is not None:
                            values[f'{prefix}/{name}'] = metrics[name]
    return rows


def step_rows(log, scenes_per_epoch, start_epoch=None):
    if not log.is_file():
        return {}
    rows = {}
    last = -1
    now = time.time()
    with log.open() as f:
        for line in f:
            if not line.startswith('{') or not line.endswith('\n'):
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if 'step' not in data or 'epoch' not in data or 'loss' not in data:
                continue
            if not any(key in data for key in ('mask_loss', 'pair_loss', 'semantic_loss')):
                continue
            if start_epoch is not None and data['epoch'] <= start_epoch:
                continue
            step = (data['epoch'] - 1) * scenes_per_epoch + data['step']
            if step <= last:
                # A resumed training process may repeat steps after its last checkpoint.
                rows = {k: v for k, v in rows.items() if k < step}
            last = step
            rows[step] = (now, loss_values(data))
    return rows


class Scalars:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        accumulator = EventAccumulator(str(directory), size_guidance={'scalars': 0}).Reload()
        self.published = {(e.step, tag): e.value for tag in accumulator.Tags()['scalars']
                          for e in accumulator.Scalars(tag)}
        self.writer = EventFileWriter(str(directory), max_queue_size=10, flush_secs=5)

    def close(self):
        self.writer.close()

    def publish(self, rows):
        pending = {}
        for step, (_, values) in rows.items():
            for tag, value in values.items():
                if not math.isfinite(value):
                    raise ValueError(f'Non-finite TensorBoard scalar {tag} at {step}')
                pending[step, tag] = struct.unpack('f', struct.pack('f', value))[0]
        changed = [step for (step, tag), value in self.published.items()
                   if (step, tag) in pending and pending[step, tag] != value]
        if changed:
            start = min(changed)
            self.writer.add_event(Event(wall_time=time.time(), step=start,
                                        session_log=SessionLog(status=SessionLog.START)))
            self.published = {key: value for key, value in self.published.items() if key[0] < start}
        additions = defaultdict(list)
        for (step, tag), value in pending.items():
            if (step, tag) not in self.published:
                additions[step].append(Summary.Value(tag=tag, simple_value=value))
        for step, values in sorted(additions.items()):
            self.writer.add_event(Event(wall_time=rows[step][0], step=step, summary=Summary(value=values)))
        if additions or changed:
            self.writer.flush()
            self.published.update(pending)
        return len(additions)


def publish_run(args, directory, settings):
    epochs = Scalars(directory/'by_epoch')
    steps = Scalars(directory/'by_scene_step')
    comparisons = {}
    if args.compare_inference:
        comparisons = {name: Scalars(directory/name) for name in ('pointcloud_cosine', 'rgbd_point_select')}
    try:
        while True:
            epoch_writes = epochs.publish(epoch_rows(args.run, args.start_epoch))
            step_writes = steps.publish(step_rows(args.log, len(settings['train']), args.start_epoch))
            epoch_writes += sum(writer.publish(epoch_rows(args.run, args.start_epoch, inference=name))
                                for name, writer in comparisons.items())
            if epoch_writes or step_writes:
                print(f'Published {epoch_writes} epoch records and {step_writes} scene-step records', flush=True)
            last_epoch = args.through_epoch or planned_epochs(args.run, settings)
            end = args.run / f'eval-epoch-{last_epoch:04d}.json'
            if args.once or end.is_file():
                break
            time.sleep(10)
    finally:
        for writer in comparisons.values():
            writer.close()
        steps.close()
        epochs.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--log', type=Path, default=RUN.parent/'train.log')
    parser.add_argument('--events', type=Path)
    parser.add_argument('--start-epoch', type=int,
                        help='Start validation at the fork epoch and training losses after it')
    parser.add_argument('--through-epoch', type=int, help='Keep publishing until this epoch has been evaluated')
    parser.add_argument('--wait-for-settings', action='store_true')
    parser.add_argument('--compare-inference', action='store_true',
                        help='Overlay the two alternate inference readouts with native point-cloud metrics')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    path = args.run/'settings.json'
    while args.wait_for_settings and not path.is_file():
        time.sleep(2)
    settings = json.loads(path.read_text())
    directory = args.events or args.run/'tensorboard'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.writer.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'TensorBoard writer already active for {directory}', flush=True)
            return
        publish_run(args, directory, settings)


if __name__ == '__main__':
    main()
