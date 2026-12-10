"""Regenerate all official ScanNet train targets using pooled V4 semantics."""

import argparse
from collections import Counter
import errno
import fcntl
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import torch

from project_paths import ODISE_CACHE, V4_POOLED_ROOT

from evaluate_f3d_semantic_visibility import JointCalibration
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture, train_mesh_candidates
from v7_target_pipeline import POOLED_RECIPE as RECIPE, export_scene
from run_v4_full_targets import DEFAULT_V3, check_target, json_file, publish, score, vertex_count
from sonata_full_data import DATASET, ROOT, ThermalGuard, save_json, split_lists


GIB = 2**30
DEFAULT_OUT = V4_POOLED_ROOT


def storage_plan(args, adapter):
    scenes = split_lists()['train']
    volumes = (args.out/'native-targets', *args.storage)
    reserves = args.reserves_gib or [8] * len(volumes)
    identity = dict(recipe=RECIPE, split='official ScanNet train', scenes=scenes,
                    calibration_sha256=sha256(adapter.read_bytes()).hexdigest(),
                    feature_width=768, target_dtype='float32', frames='all valid common RGB-D/ODISE frames',
                    storage_roots=[str(p) for p in volumes], reserves_gib=list(reserves),
                    frame_batch=args.frame_batch)
    path = args.out/'plan.json'
    for volume in volumes:
        volume.mkdir(parents=True, exist_ok=True)
        if volume.is_symlink():
            raise OSError(f'{volume}: unavailable target filesystem')
    if path.is_file():
        plan = json_file(path)
        if any(plan.get(k) != val for k, val in identity.items()):
            raise ValueError('The existing pooled V4 plan has different inputs')
        return plan

    available = {p: shutil.disk_usage(p).free - r*GIB for p, r in zip(volumes, reserves, strict=True)}
    counts = {}
    for scene in scenes:
        geom = args.v3/'geometry/train'/f'{scene}.npz'
        required = (geom, ROOT/'assets/train'/scene/f'{scene}.sens-header',
                    DATASET/'scannet_2d'/scene, ODISE_CACHE/scene)
        if missing := [p for p in required if not p.exists()]:
            raise FileNotFoundError(missing[0])
        if not any(p.is_file() for p in train_mesh_candidates(scene)):
            raise FileNotFoundError(f'{scene}: no ScanNet mesh')
        counts[scene] = vertex_count(geom)

    placed, reserved = {}, Counter()
    for scene in sorted(scenes, key=lambda s: (-counts[s], s)):
        need = counts[scene] * 3200 + 2**20
        eligible = [p for p in volumes if available[p] - reserved[p] >= need]
        if not eligible:
            total = sum(counts.values())*3200 + len(scenes)*2**20
            raise OSError(f'Full pooled V4 requires {total/GIB:.2f} GiB, '
                          f'{sum(max(0,n) for n in available.values())/GIB:.2f} GiB available after disk reserves')
        volume = min(eligible, key=lambda p: reserved[p] / available[p])
        placed[scene] = str(volume/scene)
        reserved[volume] += need
    first = ('scene0437_00', max(scenes, key=counts.get))
    plan = dict(identity, counts=counts, targets=placed,
                generation_order=list(dict.fromkeys([*first, *scenes])),
                planned_bytes={str(p): reserved[p] for p in volumes})
    save_json(path, plan)
    return plan


def scene_targets(scene, work, destination, args, models, joint, thermal, audit_path=None):
    (net, transform), encoder = models
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    try:
        reductions = capture(scene, work, net.cuda(), transform, encoder.cuda(), thermal,
                             reference_geometry=args.v3/'geometry/train'/f'{scene}.npz',
                             frame_batch=args.frame_batch, prefetch_io=True)
    finally:
        net.cpu()
        encoder.cpu()
        torch.cuda.empty_cache()
    projected = monotonic()
    for chunk in (4096, 2048, 1024, 512):
        try:
            record = export_scene(scene, work, joint, destination, geometry_root=args.v3,
                                  chunk=chunk, compact=True, audit_path=audit_path)
            break
        except torch.cuda.OutOfMemoryError:
            if chunk == 512:
                raise
            print(f'{scene}: retrying all points with smaller CUDA blocks after OOM', flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    record.update(path=str(destination), frame_batch=args.frame_batch, point_chunk=chunk,
                  frame_batch_reductions=reductions, projection_seconds=projected-start,
                  seconds=monotonic()-start, peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
    if audit_path is not None:
        record['region_audit'] = str(audit_path)
    save_json(destination/'ready.json', record)
    return record


def run(args):
    adapter = args.v3/'inputs/joint-projection.npz'
    state = args.out/'status.json'
    save_json(state, dict(recipe=RECIPE, phase='preflight'))
    plan = storage_plan(args, adapter)
    total = len(plan['scenes'])
    inspect = set(plan.get('inspect_scenes', []))
    if not inspect <= set(plan['scenes']):
        raise ValueError('Mask inspection scenes must belong to the generation plan')
    index = args.out/'targets'
    index.mkdir(exist_ok=True)
    errors_path = args.out/'generation-errors.json'
    done, errors = {}, json_file(errors_path) if errors_path.is_file() else {}
    for scene, location in plan['targets'].items():
        target = Path(location)
        if (target/'ready.json').is_file():
            record = check_target(target, plan['counts'][scene])
            if record.get('recipe') != RECIPE or record.get('scene') != scene:
                raise ValueError(f'{scene}: target recipe or identity mismatch')
            record['path'] = str(target)
            publish(index, scene, target)
            done[scene] = record
            errors.pop(scene, None)

    def update(phase, **extra):
        save_json(state, dict(recipe=RECIPE, phase=phase, total=total, completed=len(done),
                              evaluated=0, failed_scenes=len(errors), **extra))

    thermal = ThermalGuard()
    joint = JointCalibration.from_file(adapter)
    if len(done) < total:
        update('loading-teachers')
        models = load_frozen_model(), visual_encoder(Path('weights').resolve())
        scratch = (args.scratch or args.out/'staging',)
        for root in scratch:
            root.mkdir(exist_ok=True)
        for attempt in (1, 2):
            for scene in plan['generation_order']:
                if scene in done:
                    continue
                thermal.check()
                target = Path(plan['targets'][scene])
                audit = args.out/'region-audit'/f'{scene}.npz' if scene in inspect else None
                failure = None
                for staging in scratch:
                    if shutil.disk_usage(staging).free < 12*GIB and staging != scratch[-1]:
                        continue
                    update('generating', scene=scene, attempt=attempt, scratch=str(staging))
                    try:
                        with tempfile.TemporaryDirectory(prefix=f'{scene}-', dir=staging) as work:
                            record = scene_targets(scene, Path(work), target, args, models, joint, thermal,
                                                   audit_path=audit)
                        check_target(target, plan['counts'][scene])
                        publish(index, scene, target)
                    except (OSError, ValueError, AssertionError, torch.cuda.OutOfMemoryError) as error:
                        failure = dict(attempt=attempt, type=type(error).__name__, error=str(error))
                        if isinstance(error, OSError) and error.errno == errno.ENOSPC and staging != scratch[-1]:
                            print(f'{scene}: restarting on the next scratch filesystem', flush=True)
                            continue
                        break
                    else:
                        failure = None
                        done[scene] = record
                        errors.pop(scene, None)
                        print(json.dumps(dict(completed=len(done), total=total, **record)), flush=True)
                        break
                if failure is not None:
                    errors[scene] = failure
                    print(scene, failure, flush=True)
                save_json(errors_path, errors)
                update('generating', scene=scene, attempt=attempt)
                gc.collect()
                torch.cuda.empty_cache()
            if len(done) == total:
                break
    if len(done) != total:
        raise RuntimeError(f'{total-len(done)} training scenes require retry, see {errors_path}')
    save_json(index/'summary.json', done)
    torch.cuda.empty_cache()
    result = score(args, plan, adapter, done)
    save_json(state, dict(recipe=RECIPE, phase='completed', completed=total, total=total,
                          evaluated=result['scenes'], metrics=str(args.out/'teacher-metrics/summary.json'),
                          **thermal.summary()))
    print(json.dumps(result), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--v3', type=Path, default=DEFAULT_V3)
    parser.add_argument('--frame-batch', type=int, default=4)
    parser.add_argument('--storage', nargs='*', type=Path, default=[])
    parser.add_argument('--reserves-gib', nargs='+', type=int)
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args()
    args.storage = [p.expanduser().resolve() for p in args.storage]
    if args.reserves_gib and (len(args.reserves_gib) != len(args.storage) + 1 or min(args.reserves_gib) < 0):
        parser.error('--reserves-gib needs one nonnegative value per target location')
    args.recipe = RECIPE
    args.out = args.out.resolve()
    if args.frame_batch < 1:
        parser.error('Frame batch must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with (args.out/'export.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as error:
            file = args.out/'status.json'
            state = json_file(file) if file.is_file() else {}
            save_json(file, dict(state, recipe=RECIPE, phase='failed', last_phase=state.get('phase'),
                                 error=str(error)))
            raise


if __name__ == '__main__':
    main()
