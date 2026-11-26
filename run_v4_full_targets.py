"""Generate and score full ScanNet train V4 point targets across mounted volumes."""

import argparse
from collections import Counter
import csv
import fcntl
from hashlib import sha256
import gc
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import numpy as np
from numpy.lib import format as npformat
import torch

from evaluate_f3d_semantic_visibility import JointCalibration
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from project_paths import V3_ROOT, V4_ROOT
from prepare_v4_evidence_stream import capture, make_target, train_mesh_candidates
from sonata_full_data import DATASET, ROOT, ThermalGuard, save_json, split_lists
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth
from v4_selected_semantics import TARGET_RECIPE


GIB = 2**30
VOCABS = ('20', '200')
TARGET_BYTES_PER_POINT = 768 * 4 + 64
DEFAULT_ROOT = V4_ROOT / 'full'
DEFAULT_V3 = V3_ROOT


def json_file(path):
    return json.loads(path.read_text())


def vertex_count(path):
    with zipfile.ZipFile(path) as archive, archive.open('coord.npy') as stream:
        version = npformat.read_magic(stream)
        reader = npformat.read_array_header_1_0 if version == (1, 0) else npformat.read_array_header_2_0
        shape, _, _ = reader(stream)
    if len(shape) != 2 or shape[1] != 3 or not shape[0]:
        raise ValueError(f'Invalid coordinate shape in {path}')
    return shape[0]


def status(args, phase, **other):
    save_json(args.out / 'status.json', dict(recipe=TARGET_RECIPE, phase=phase, **other))


def storage_plan(args, scenes, adapter):
    path = args.out / 'plan.json'
    volumes = [(args.out / 'native-targets').resolve(), *(p.resolve() for p in args.storage)]
    if len(args.reserves_gib) != len(volumes):
        raise ValueError('Provide one free-space reserve for each storage root, including the primary')
    calibration = sha256(adapter.read_bytes()).hexdigest()
    identity = dict(split='official ScanNet train', scenes=scenes,
                    calibration_sha256=calibration, target_dtype='float32', feature_width=768,
                    frames='all valid common RGB-D/ODISE frames', vertices='full ScanNet mesh',
                    estimator=TARGET_RECIPE, scratch=str(args.scratch.resolve()),
                    storage_roots=[str(p) for p in volumes], reserves_gib=args.reserves_gib)
    if path.is_file():
        saved = json_file(path)
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError('Existing full V4 plan has different inputs or storage roots')
        if any(not volume.is_dir() for volume in volumes):
            raise FileNotFoundError('A configured V4 target directory is unavailable')
        return saved

    for volume in volumes:
        volume.mkdir(parents=True, exist_ok=True)
    if len({p.stat().st_dev for p in volumes}) != len(volumes):
        raise ValueError('Storage roots must be on distinct mounted filesystems')
    avail = {p: shutil.disk_usage(p).free - reserve * GIB
             for p, reserve in zip(volumes, args.reserves_gib, strict=True)}
    if min(avail.values()) <= 0:
        raise OSError('A V4 target volume has insufficient space for its reserve')
    counts = {scene: vertex_count(args.v3 / 'geometry/train' / f'{scene}.npz') for scene in scenes}
    for scene in scenes:
        train_assets = ROOT / 'assets/train' / scene
        gt = ROOT / 'assets/train-eval' / scene
        required = [train_assets / f'{scene}.sens-header']
        required += [gt / f'{scene}{suffix}' for suffix in ('.aggregation.json', '_vh_clean_2.0.010000.segs.json')]
        required += [DATASET / 'scannet_3d/train' / f'{scene}_vh_clean_2.pth']
        if missing := [str(p) for p in required if not p.is_file()]:
            raise FileNotFoundError(missing[0])
        if not any(path.is_file() for path in train_mesh_candidates(scene)):
            raise FileNotFoundError(f'{scene}: missing both cached and raw ScanNet mesh')
        if not (DATASET / 'scannet_2d' / scene).is_dir() or not (DATASET.parent / 'odise_features' / scene).is_dir():
            raise FileNotFoundError(f'{scene}: missing RGB-D or ODISE inputs')

    reuse = {}
    if args.reuse is not None:
        if not (args.reuse / 'summary.json').is_file():
            raise FileNotFoundError(f'Missing validated target summary in {args.reuse}')
        for scene in json_file(args.reuse / 'summary.json'):
            if scene in counts:
                existing = (args.reuse / scene).resolve(strict=True)
                check_target(existing, counts[scene])
                reuse[scene] = str(existing)
    written = Counter()
    allocated = {}
    fresh = sorted(set(scenes) - set(reuse), key=lambda s: (-counts[s], s))
    for scene in fresh:
        need = counts[scene] * TARGET_BYTES_PER_POINT + 2**20
        eligible = [p for p in volumes if avail[p] - written[p] >= need]
        if not eligible:
            raise OSError('Full V4 target plan does not fit the configured volumes')
        volume = min(eligible, key=lambda p: written[p] / avail[p])
        allocated[scene] = str(volume / scene)
        written[volume] += need
    # Verify both a short and the largest fresh scene early, then process by ID.
    order = [min(fresh, key=lambda s: (counts[s], s)), fresh[0]] if len(fresh) > 1 else fresh
    order += sorted(set(fresh) - set(order))
    saved = dict(identity, counts=counts, reused_targets=reuse, new_targets=allocated,
                 generation_order=order, planned_new_bytes={str(p): written[p] for p in volumes})
    save_json(path, saved)
    return saved


def check_target(target, n):
    ready = json_file(target / 'ready.json')
    array = np.load(target / 'new-f3d.npy', mmap_mode='r', allow_pickle=False)
    if (ready.get('recipe') != TARGET_RECIPE or ready['vertices'] != n
            or array.shape != (n, 768) or array.dtype != np.float32
            or not (target / 'new-meta.npz').is_file()):
        raise ValueError(f'Invalid completed V4 target in {target}')
    return ready


def publish(out, scene, physical):
    link = out / scene
    if link.is_symlink():
        if link.resolve(strict=True) != physical:
            raise ValueError(f'{scene}: target link points to a different store')
    else:
        link.symlink_to(physical, target_is_directory=True)


def generate(args, plan, adapter, thermal):
    index = args.out / 'targets'
    index.mkdir(exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    report = {}
    total = len(plan['scenes'])
    for scene, name in {**plan['reused_targets'], **plan['new_targets']}.items():
        path = Path(name)
        if (path / 'ready.json').is_file():
            report[scene] = dict(check_target(path, plan['counts'][scene]),
                                 reused=scene in plan['reused_targets'], path=name)
            publish(index, scene, path)
    save_json(index / 'summary.json', report)
    pending = [s for s in plan['generation_order'] if s not in report]
    if not pending:
        return report

    status(args, 'loading-teachers', completed=len(report), evaluated=0, total=total)
    net, transform = load_frozen_model()
    encoder = visual_encoder(Path('weights').resolve())
    joint = JointCalibration.from_file(adapter)
    errors_path = args.out / 'generation-errors.json'
    errors = json_file(errors_path) if errors_path.is_file() else {}
    for scene in pending:
        started = time.monotonic()
        target = Path(plan['new_targets'][scene])
        needed = plan['counts'][scene] * TARGET_BYTES_PER_POINT + 2**20
        if shutil.disk_usage(target.parent).free < needed:
            raise OSError(f'{scene}: insufficient space in {target.parent}')
        try:
            torch.cuda.reset_peak_memory_stats()
            status(args, 'projection', completed=len(report), evaluated=0, total=total, scene=scene, failed=len(errors))
            net.cuda()
            encoder.cuda()
            with tempfile.TemporaryDirectory(prefix=f'{scene}-', dir=args.scratch) as scratch:
                work = Path(scratch)
                batch_retries = capture(scene, work, net, transform, encoder, thermal,
                                        reference_geometry=args.v3 / 'geometry/train' / f'{scene}.npz',
                                        frame_batch=args.frame_batch, prefetch_io=args.prefetch_io)
                capture_seconds = time.monotonic() - started
                net.cpu()
                encoder.cpu()
                torch.cuda.empty_cache()
                status(args, 'fusion', completed=len(report), evaluated=0, total=total, scene=scene, failed=len(errors))
                for bank_device, point_chunk in (('cuda', 4096), ('cpu', 2048), ('cpu', 1024)):
                    try:
                        result = make_target(scene, work, target, args.v3, joint, reuse_evidence=True,
                                             indexed_proposals=args.indexed_proposals, bank_device=bank_device,
                                             prefetch_io=args.prefetch_io, point_chunk=point_chunk)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if point_chunk == 1024:
                            raise
                        print(f'{scene}: retry with CPU camera bank and smaller point chunks', flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
        except (OSError, ValueError, AssertionError, torch.cuda.OutOfMemoryError) as error:
            errors[scene] = {'type': type(error).__name__, 'error': str(error)}
            save_json(errors_path, errors)
            print(f'{scene}: {type(error).__name__}: {error}', flush=True)
            net.cpu()
            encoder.cpu()
            torch.cuda.empty_cache()
            continue
        torch.cuda.empty_cache()
        errors.pop(scene, None)
        row = dict(result, capture_seconds=capture_seconds, seconds=time.monotonic() - started,
                   peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20, bank_device=bank_device,
                   point_chunk=point_chunk,
                   indexed_proposals=args.indexed_proposals, lseg_frame_batch_requested=args.frame_batch,
                   lseg_batch_reductions=batch_retries, prefetch_io=args.prefetch_io,
                   reused=False, path=str(target))
        save_json(target / 'ready.json', row)
        publish(index, scene, target)
        report[scene] = row
        save_json(index / 'summary.json', report)
        save_json(errors_path, errors)
        print(json.dumps(dict(completed=len(report), total=total, scene=scene, **row)), flush=True)
    if set(report) != set(plan['scenes']):
        raise RuntimeError(f'{total-len(report)} train targets are pending; see {errors_path}')
    return report


def scene_metrics(scene, target, geometry, joint, maps):
    truth, source = train_ground_truth(scene, geometry, maps)
    with np.load(target / 'new-meta.npz', allow_pickle=False) as archive:
        unobserved = archive['unobserved']
        confidence = archive['confidence']
    field = np.load(target / 'new-f3d.npy', mmap_mode='c', allow_pickle=False)
    n = len(field)
    if (unobserved.shape != (n,) or confidence.shape != (n,)
            or any(labels.shape != (n,) for labels in truth.values())):
        raise ValueError(f'{scene}: evaluation vertex arrays differ in size')
    totals = {name: {n: np.zeros((4, int(n)), np.int64) for n in VOCABS}
              for name in ('full', 'observed', 'propagated')}
    for start in range(0, n, 8192):
        part = slice(start, start + 8192)
        query = joint.classify(torch.as_tensor(field[part], device='cuda'))
        unseen = unobserved[part]
        for size in VOCABS:
            pred, gt = query[size], truth[size][part]
            totals['full'][size] += confusion(pred, gt, int(size))
            totals['observed'][size] += confusion(pred[~unseen], gt[~unseen], int(size))
            totals['propagated'][size] += confusion(pred[unseen], gt[unseen], int(size))
    return dict(scene=scene, vertices=n, gt_source=source, observed=int((~unobserved).sum()),
                zero_confidence=int((confidence == 0).sum()),
                counts={k: {n: value.tolist() for n, value in rows.items()} for k, rows in totals.items()})


def score(args, plan, adapter, report):
    output = args.out / 'teacher-metrics'
    joint = JointCalibration.from_file(adapter)
    maps = label_maps()
    groups = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
    with np.load(args.v3 / 'inputs/eval-text-banks.npz', allow_pickle=False) as archive:
        groups['200'].update({group: archive[group] for group in ('head', 'common', 'tail')})
    total_counts, rows = {}, []
    for pos, scene in enumerate(plan['scenes'], 1):
        status(args, 'teacher-evaluation', completed=len(report), total=len(plan['scenes']),
               evaluated=pos-1, scene=scene)
        path = output / 'scenes' / f'{scene}.json'
        result = json_file(path) if path.is_file() else {}
        if result.get('recipe') != TARGET_RECIPE:
            result = scene_metrics(scene, Path(report[scene]['path']), args.v3 / 'geometry', joint, maps)
            result['recipe'] = TARGET_RECIPE
            save_json(path, result)
        row = {k: result[k] for k in ('scene', 'vertices', 'observed', 'zero_confidence', 'gt_source')}
        for domain, by_size in result['counts'].items():
            for n, values in by_size.items():
                counts = np.asarray(values, dtype=np.int64)
                total_counts.setdefault((domain, n), np.zeros_like(counts))
                total_counts[domain, n] += counts
                for group, mask in groups[n].items():
                    values = metrics(counts, mask)
                    for key in ('mIoU', 'mAcc'):
                        row[f'{domain}_{n}_{group}_{key}'] = values[key]
        rows.append(row)
    pooled = {d: {n: {group: metrics(total_counts[d, n], mask) for group, mask in groups[n].items()}
                  for n in VOCABS} for d in ('full', 'observed', 'propagated')}
    with (output / 'per-scene.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(recipe=TARGET_RECIPE, split='official train, pseudo-target evaluation', scenes=len(rows),
                  vertices=sum(r['vertices'] for r in rows), observed=sum(r['observed'] for r in rows),
                  zero_confidence=sum(r['zero_confidence'] for r in rows), metrics=pooled)
    save_json(output / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--storage', type=Path, nargs='+', default=[],
                        help='Additional target directories on separate mounted filesystems')
    parser.add_argument('--reserves-gib', type=int, nargs='+',
                        help='Free-space reserves for primary and additional volumes, in order')
    parser.add_argument('--scratch', type=Path, help='Temporary staging root, defaults to OUTPUT/staging')
    parser.add_argument('--reuse', type=Path, help='Reuse verified targets with the same recipe from a separate export')
    parser.add_argument('--inputs', '--v3', dest='v3', type=Path, default=DEFAULT_V3)
    parser.add_argument('--scenes', nargs='+', help='Subset of official train for a smoke run')
    parser.add_argument('--frame-batch', type=int, default=4, help='Maximum LSeg batch at fixed resolution')
    parser.add_argument('--indexed-proposals', action='store_true', help='Use exact sparse candidate retrieval')
    parser.add_argument('--prefetch-io', action='store_true', help='Overlap frame preparation and temporary I/O')
    args = parser.parse_args()
    args.scratch = args.scratch or args.out / 'staging'
    args.reserves_gib = args.reserves_gib or [12] * (1 + len(args.storage))
    if min(args.reserves_gib) < 0:
        parser.error('--reserves-gib values must be nonnegative')
    if args.frame_batch < 1:
        parser.error('--frame-batch must be positive')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'export.lock').open('a') as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status(args, 'preflight')
            official = split_lists()['train']
            scenes = args.scenes or official
            if len(set(scenes)) != len(scenes) or not set(scenes) <= set(official):
                raise ValueError('Expected unique official ScanNet train scenes')
            adapter = args.v3 / 'inputs/joint-projection.npz'
            plan = storage_plan(args, scenes, adapter)
            thermal = ThermalGuard()
            report = generate(args, plan, adapter, thermal)
            result = score(args, plan, adapter, report)
            status(args, 'completed', completed=len(report), evaluated=result['scenes'],
                   total=len(scenes), metrics=str(args.out / 'teacher-metrics/summary.json'), **thermal.summary())
            print(json.dumps(result), flush=True)
        except Exception as error:
            path = args.out / 'status.json'
            previous = json_file(path) if path.is_file() else {}
            status(args, 'failed', **dict({k: v for k, v in previous.items() if k != 'phase'},
                                          last_phase=previous.get('phase'), error=str(error)))
            raise


if __name__ == '__main__':
    main()
