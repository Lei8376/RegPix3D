"""Distill one confidence-weighted V4 semantic feature per point into Sonata."""

import argparse
from collections import deque
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from project_paths import V3_ROOT
from sonata_full_data import ThermalGuard, save_json, split_lists
from train_sonata_v1_masks import (
    AdaptiveBudget, MIB, SONATA, cleanup, is_cuda_oom, load_backbone, load_scene,
    partition, point_input, tensor,
)
from train_sonata_v3_student_pilot import SEMANTIC_SAMPLES, Student, evaluate, sample
from train_v4_confidence_pilot import activate_state, persist_state, point_weights


DEFAULT_INPUTS = V3_ROOT
GIB = 2**30


def wait_for_teacher(args, scenes):
    export = args.wait_for_export
    if args.targets.resolve() != (export / 'targets').resolve():
        raise ValueError('Training targets must match the queued teacher export')
    previous = None
    while True:
        path = export / 'status.json'
        teacher = json.loads(path.read_text()) if path.is_file() else {}
        if teacher.get('phase') == 'completed':
            metrics = json.loads((export / 'teacher-metrics/summary.json').read_text())
            plan = json.loads((export / 'plan.json').read_text())
            targets = json.loads((args.targets / 'summary.json').read_text())
            adapter = args.inputs / 'inputs/joint-projection.npz'
            recipe = teacher.get('recipe')
            if (list(scenes) != plan['scenes'] or set(targets) != set(scenes)
                    or teacher.get('completed') != len(scenes) or metrics.get('scenes') != len(scenes)
                    or teacher.get('evaluated') != len(scenes)
                    or metrics.get('split') != 'official train, pseudo-target evaluation'
                    or (recipe is not None and (metrics.get('recipe') != recipe or plan.get('estimator') != recipe
                                                or any(row.get('recipe') != recipe for row in targets.values())))
                    or sha256(adapter.read_bytes()).hexdigest() != plan['calibration_sha256']):
                raise ValueError('Completed export does not match the full V4 student inputs')
            return
        state = dict(phase='waiting-for-teacher', epoch=0, total_epochs=args.epochs,
                     teacher_phase=teacher.get('phase', 'pending'),
                     teacher_completed=teacher.get('completed', 0), teacher_total=len(scenes),
                     teacher_evaluated=teacher.get('evaluated', 0))
        if teacher.get('error'):
            state['teacher_error'] = teacher['error']
        if previous != state:
            save_json(args.out / 'status.json', state)
            previous = state
        time.sleep(30)


class CheckpointStore:
    def __init__(self, index, locations):
        self.index = index.resolve()
        self.locations = [(Path(path).resolve(), int(reserve) * GIB)
                          for path, reserve in locations]
        if any(reserve < 0 for _, reserve in self.locations):
            raise ValueError('Checkpoint reserves must be nonnegative')

    def initialize(self):
        self.index.mkdir(parents=True, exist_ok=True)
        for root, _ in self.locations:
            root.mkdir(parents=True, exist_ok=True)
            for checkpoint in root.glob('epoch-*.pth'):
                self.publish(checkpoint)

    def publish(self, checkpoint):
        link = self.index / checkpoint.name
        if link.is_symlink() or link.exists():
            if link.resolve(strict=True) != checkpoint:
                raise ValueError(f'Conflicting checkpoint destinations for {checkpoint.name}')
        else:
            link.symlink_to(checkpoint)

    def existing(self):
        return sorted(self.index.glob('epoch-*.pth'), key=lambda path: int(path.stem.split('-')[-1]))

    def save(self, model, optimizer, epoch):
        if not self.locations:
            persist_state(self.index / f'epoch-{epoch:04d}.pth', model, optimizer, epoch)
            return
        available = [(shutil.disk_usage(root).free - reserve, root) for root, reserve in self.locations]
        free, root = max(available)
        if free < 2 * GIB:
            raise OSError('All V4 student checkpoint volumes are below the configured free-space reserve')
        path = root / f'epoch-{epoch:04d}.pth'
        persist_state(path, model, optimizer, epoch)
        self.publish(path)


def read_target(root, scene, propagation_share):
    folder = root / scene
    with np.load(folder / 'new-meta.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('coord', 'color', 'normal')}
        confidence = archive['confidence']
        propagated = archive['unobserved']
    field = np.load(folder / 'new-f3d.npy', mmap_mode='r', allow_pickle=False)
    n = len(data['coord'])
    if (not n or field.shape != (n, 768) or field.dtype != np.float32
            or any(points.shape != (n, 3) for points in data.values())
            or confidence.shape != (n,) or propagated.shape != (n,)
            or propagated.dtype != np.bool_ or not np.isfinite(confidence).all()
            or not ((confidence >= 0) & (confidence <= 1)).all()):
        raise ValueError(f'{scene}: invalid V4 point supervision')
    weight = point_weights(confidence, propagated, 'source_confidence', propagation_share)
    return dict(data, f3d=field, point_weight=weight,
                weight_total=float(weight.sum(dtype=np.float64)))


def backward_shard(model, point, inverse, data, ids, rng, semantic_samples):
    selected = sample(np.arange(len(ids)), semantic_samples, rng)
    voxels, restored = torch.unique(inverse[tensor(selected)], sorted=True, return_inverse=True)
    student = normalize(model.project(model.encode(point)[voxels]), dim=1)[restored]
    sampled_ids = ids[selected]
    teacher = normalize(tensor(data['f3d'][sampled_ids]).float(), dim=1)
    errors = 1 - (student * teacher).sum(1)
    # Uniformly sampled points estimate their shard's full weighted sum. Each
    # shard uses the same scene denominator, including after an OOM retry.
    loss = ((errors * tensor(data['point_weight'][sampled_ids])).sum()
            * (len(ids) / len(selected)) / data['weight_total'])
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite V4 point distillation loss')
    loss.backward()
    return float(loss.detach())


def train_scene(model, optimizer, data, budget, thermal, scene_seed, backward):
    all_ids = np.arange(len(data['coord']))
    for _ in range(12):
        rng = np.random.default_rng(scene_seed)
        pending = deque([all_ids])
        optimizer.zero_grad(set_to_none=True)
        loss = peak_mib = 0.
        max_voxels = 0
        split = False
        while pending:
            ids = pending.popleft()
            thermal.check()
            torch.cuda.reset_peak_memory_stats()
            voxels = len(ids)
            point = inverse = None
            try:
                point, inverse = point_input(data, ids)
                voxels = len(point.feat)
                if voxels > budget.limit and len(ids) > 2:
                    left, right = partition(ids, data['coord'])
                    pending.extendleft((right, left))
                    split = True
                    continue
                loss += backward(model, point, inverse, data, ids, rng)
            except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
                if not is_cuda_oom(error):
                    raise
                budget.oom(voxels)
                print(f'CUDA OOM at {voxels} voxels. Retrying scene with {budget.limit}.', flush=True)
                break
            finally:
                del point, inverse
            peak_mib = max(peak_mib, torch.cuda.max_memory_allocated() / MIB)
            max_voxels = max(max_voxels, voxels)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5., error_if_nonfinite=True)
            optimizer.step()
            peak_mib = max(peak_mib, torch.cuda.max_memory_allocated() / MIB)
            budget.update(max_voxels, peak_mib, split)
            return loss, peak_mib
        optimizer.zero_grad(set_to_none=True)
        cleanup()
    raise RuntimeError('Cannot fit scene using adaptive voxel sharding')


class ValidationScenes:
    def __init__(self, root, scene_ids):
        self.paths = {scene: root / f'{scene}.npz' for scene in scene_ids}
        missing = [str(path) for path in self.paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f'Missing {len(missing)} validation inputs, first: {missing[0]}')

    def items(self):
        for scene, path in self.paths.items():
            yield scene, load_scene(path, False)

    def __len__(self):
        return len(self.paths)


def run(args):
    official = split_lists()
    plan = json.loads(args.plan.read_text()) if args.plan else official
    train, val = plan['train'], plan['val']
    for name, scenes in (('train', train), ('val', val)):
        if not scenes or len(scenes) != len(set(scenes)) or not set(scenes) <= set(official[name]):
            raise ValueError(f'Expected unique official {name} scenes')
    if args.wait_for_export:
        wait_for_teacher(args, train)
    missing = [s for s in train if not all((args.targets / s / name).is_file()
              for name in ('ready.json', 'new-f3d.npy', 'new-meta.npz'))]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} V4 training targets, first: {missing[0]}')

    validation = ValidationScenes(args.inputs / 'validation', val)
    with np.load(args.inputs / 'inputs/joint-projection.npz', allow_pickle=False) as archive:
        queries = tensor(archive['query']).float()
    banks = {'20': queries[:20], '200': queries[20:]}
    subsets = {n: {'all': np.ones(int(n), bool)} for n in banks}
    with np.load(args.inputs / 'inputs/eval-text-banks.npz', allow_pickle=False) as archive:
        subsets['200'].update({name: archive[name] for name in ('head', 'common', 'tail')})

    store = CheckpointStore(args.checkpoints, args.checkpoint_location)
    settings = dict(train=train, val=val, targets=str(args.targets.resolve()),
                    inputs=str(args.inputs.resolve()), weights=str(args.weights.resolve()),
                    seed=args.seed, voxel_budget=args.voxels, semantic_samples=args.semantic_samples,
                    propagation_share=args.propagation_share, interval=args.interval,
                    backbone_lr=2e-5, head_lr=3e-4)
    settings_path = args.out / 'settings.json'
    storage = [[str(path), bytes_reserved // GIB] for path, bytes_reserved in store.locations]
    if settings_path.exists():
        previous = json.loads(settings_path.read_text())
        saved_settings = {key: previous.get(key) for key in settings}
        if (saved_settings != settings or previous.get('checkpoints') != str(store.index)
                or previous.get('checkpoint_locations', []) != storage):
            raise ValueError('V4 training settings differ from the saved run')
    elif store.existing() or any(next(root.glob('epoch-*.pth'), None) for root, _ in store.locations):
        raise ValueError('Checkpoint directory already belongs to another run')
    store.initialize()
    checkpoints = store.existing()
    save_json(settings_path, dict(settings, epochs=args.epochs,
                                  checkpoints=str(store.index), checkpoint_locations=storage))

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = Student(load_backbone(args.weights, 'bf16')).cuda()
    optimizer = torch.optim.AdamW([
        dict(params=model.backbone.parameters(), lr=settings['backbone_lr']),
        dict(params=model.semantic.parameters(), lr=settings['head_lr']),
    ], foreach=False)
    start = activate_state(checkpoints[-1], model, optimizer) if checkpoints else 0
    if start > args.epochs:
        raise ValueError('Requested training end precedes the latest checkpoint')
    thermal = ThermalGuard()
    budget = AdaptiveBudget(args.voxels)
    backward = partial(backward_shard, semantic_samples=args.semantic_samples)
    indices = {name: i for i, name in enumerate(train)}

    def status(phase, epoch, **extra):
        save_json(args.out / 'status.json', dict(phase=phase, epoch=epoch,
                                                total_epochs=args.epochs, **extra))

    def validate(epoch):
        status('evaluation', epoch, validation_scenes=len(validation))
        evaluate(model, validation, banks, subsets, thermal, args.out, epoch)

    if start and not (args.out / f'eval-epoch-{start:04d}.json').is_file():
        validate(start)
    for epoch in range(start + 1, args.epochs + 1):
        begin = time.monotonic()
        model.train()
        losses = []
        peak = 0.
        for pos, scene in enumerate(np.random.default_rng(args.seed + epoch).permutation(train), 1):
            status('training', epoch, scene=scene, step=pos, steps_per_epoch=len(train))
            data = read_target(args.targets, scene, args.propagation_share)
            seed = args.seed + epoch * 1009 + indices[scene]
            loss, peak_mib = train_scene(model, optimizer, data, budget, thermal, seed, backward)
            losses.append(loss)
            peak = max(peak, peak_mib)
            del data
        mean = float(np.mean(losses))
        row = dict(epoch=epoch, loss=mean, semantic_loss=mean, peak_cuda_mib=peak,
                   seconds=time.monotonic() - begin)
        save_json(args.out / f'train-epoch-{epoch:04d}.json', row)
        print(json.dumps(row), flush=True)
        if epoch % args.interval == 0 or epoch == args.epochs:
            store.save(model, optimizer, epoch)
            validate(epoch)
    status('completed', args.epochs, **thermal.summary())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--checkpoint-location', action='append', default=[], nargs=2,
                        metavar=('DIRECTORY', 'RESERVE_GIB'), help='Physical storage for checkpoints')
    parser.add_argument('--plan', type=Path, help='Explicit official train/val subset for a pilot')
    parser.add_argument('--wait-for-export', type=Path, help='Start only after the full teacher export is scored')
    parser.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--weights', type=Path, default=SONATA / 'inputs/sonata.pth')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--interval', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1463)
    parser.add_argument('--voxels', type=int, default=160000)
    parser.add_argument('--semantic-samples', type=int, default=SEMANTIC_SAMPLES)
    parser.add_argument('--propagation-share', type=float, default=.02)
    args = parser.parse_args()
    if min(args.epochs, args.interval, args.voxels, args.semantic_samples) < 1:
        parser.error('Epochs, checkpoint interval, and batch limits must be positive')
    if not 0 < args.propagation_share < 1:
        parser.error('--propagation-share must be between 0 and 1')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    try:
        run(args)
    except Exception as error:
        path = args.out / 'status.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        save_json(path, dict(state, phase='failed', error=str(error)))
        raise


if __name__ == '__main__':
    main()
