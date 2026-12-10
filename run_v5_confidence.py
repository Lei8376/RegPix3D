"""Replay the production V4 evidence and publish V5 confidence alongside its shared features."""
import fcntl
import gc
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import torch

from project_paths import V3_ROOT, V4_POOLED_ROOT, V5_ROOT, V5_STORAGE, V5_SCRATCH

from evaluate_f3d_semantic_visibility import JointCalibration
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture, train_mesh_candidates
from prepare_v4_confidence_targets import write_array
from sonata_full_data import ThermalGuard, save_json, split_lists
from v7_target_pipeline import CONFIDENCE_ADJUSTMENT, halves, load_selected_semantics, view_reliability

V4, V3, OUT, STORE = V4_POOLED_ROOT, V3_ROOT, V5_ROOT, V5_STORAGE
RECIPE = 'v5-pooled-view-confidence-020'


def is_oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, torch.AcceleratorError) and 'out of memory' in str(error).lower())


def release_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def capture_projection(scene, temp, v3_geometry, source, models, thermal, frame_batch):
    (net, transform), encoder = models
    archived_edges = not any(path.is_file() for path in train_mesh_candidates(scene))
    for batch in dict.fromkeys((frame_batch, min(frame_batch, 2), 1)):
        work = temp/f'batch-{batch}'
        try:
            capture(scene, work, net.cuda(), transform, encoder.cuda(), thermal,
                    reference_geometry=v3_geometry, frame_batch=batch, prefetch_io=True,
                    vertices_only=archived_edges)
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
            if not is_oom(error) or batch == 1:
                raise
            print(f'{scene}: projection OOM at batch {batch}; retrying every frame', flush=True)
        else:
            if archived_edges:
                with np.load(source/'new-meta.npz', allow_pickle=False) as old:
                    with np.load(v3_geometry, allow_pickle=False) as original:
                        np.testing.assert_array_equal(old['coord'], original['coord'])
                    np.savez(work/'evidence'/scene/'mesh.npz', xyz=old['coord'], edges=old['edges'])
                print(f'{scene}: reused the archived V4 adjacency and vertex order', flush=True)
            return work
        finally:
            net.cpu()
            encoder.cpu()
            torch.cuda.empty_cache()
        release_cuda()


@torch.inference_mode()
def calculate(scene, work, source, joint, chunk, *, fast=True, host_accumulator=False):
    selected = load_selected_semantics(
        scene, work, joint, return_evidence=True, geometry_root=V3, compact=True,
        chunk=chunk, confidence_only=fast)
    if fast:
        xyz, capture_meta, ctx, old_confidence = selected
    else:
        index, capture_meta, ctx = selected[:3]
        xyz, old_confidence = index.xyz, selected[-2]['pooled_A_confidence']
        del index
    del selected
    original = json.loads((source/'ready.json').read_text())
    with np.load(source/'new-meta.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(xyz, data['coord'])
        meta = {k: data[k] for k in ('confidence', 'unobserved')}
    np.testing.assert_array_equal(~ctx['visible'], meta['unobserved'])
    np.testing.assert_array_equal(old_confidence, meta['confidence'])
    if capture_meta['split'] != 'train' or len(ctx['frames']) != original['frames']:
        raise ValueError(f'{scene}: replay frame inventory differs from V4')
    accumulator = 'cpu' if host_accumulator else 'cuda'
    if accumulator == 'cuda':
        try:
            h = halves(scene, joint, ctx['frames'], len(meta['confidence']), base=work, chunk=chunk)
            use, residual = view_reliability(h, ctx, meta)
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
            if not is_oom(error):
                raise
            accumulator = 'cpu'
    if accumulator == 'cpu':
        h = None
        release_cuda()
        print(f'{scene}: accumulating all camera observations in FP32 host memory', flush=True)
        h = halves(scene, joint, ctx['frames'], len(meta['confidence']), base=work,
                   chunk=min(chunk, 1024), accumulator_device=accumulator)
        use, residual = view_reliability(h, ctx, meta)
    base = meta['confidence']
    confidence = np.clip(base + CONFIDENCE_ADJUSTMENT * residual, 0, 1)
    np.testing.assert_array_equal(confidence[~use], base[~use])
    if not np.isfinite(confidence).all():
        raise ValueError(f'{scene}: nonfinite confidence')
    return confidence, dict(vertices=len(base), frames=len(ctx['frames']), measured=int(use.sum()),
                            changed=int(np.count_nonzero(confidence != base)),
                            mean_abs_change=float(np.abs(confidence-base).mean()), chunk=chunk,
                            accumulator_device=accumulator)


def recover_projection(scratch, scene):
    """Reuse a completed projection left behind by an interrupted replay."""
    for folder in sorted(scratch.glob(f'{scene}-*'), reverse=True):
        evidence = folder/'evidence'/scene
        manifest = evidence/'capture.json'
        if not manifest.is_file() or not (evidence/'mesh.npz').is_file():
            continue
        record = json.loads(manifest.read_text())
        frames = record['frames']
        if record['scene'] == scene and record['split'] == 'train' and frames and all(
                (evidence/f"pixel-{row['id']}.npy").is_file()
                and (evidence/f"mask-{row['id']}.npz").is_file()
                and (folder/'maskclip'/f"{scene}_{row['id']}.npz").is_file()
                for row in frames):
            return folder
    return None


def run():
    v4_plan = json.loads((V4/'plan.json').read_text())
    adapter = V3/'inputs/joint-projection.npz'
    digest = sha256(adapter.read_bytes()).hexdigest()
    scenes = split_lists()['train']
    if v4_plan['scenes'] != scenes or v4_plan['calibration_sha256'] != digest:
        raise ValueError('Official train split or common feature space differs from V4')
    for scene in scenes:
        for name in ('ready.json', 'new-f3d.npy', 'new-meta.npz'):
            if not (V4/'targets'/scene/name).is_file():
                raise FileNotFoundError(f'{scene}/{name}')
    (STORE/'targets').mkdir(parents=True, exist_ok=True)
    # Scratch is sequential and temporary. The published overlay lives on /mnt/c.
    scratch = V5_SCRATCH
    scratch.mkdir(parents=True, exist_ok=True)
    targets = OUT/'targets'
    targets.symlink_to(STORE/'targets', target_is_directory=True) if not targets.exists() else None
    if targets.resolve() != STORE/'targets':
        raise ValueError('Unexpected V5 target destination')
    plan = dict(recipe=RECIPE, split='official ScanNet train', scenes=scenes,
                calibration_sha256=digest, v4=str(V4), adjustment=CONFIDENCE_ADJUSTMENT, frame_batch=v4_plan['frame_batch'])
    if (OUT/'plan.json').exists() and json.loads((OUT/'plan.json').read_text()) != plan:
        raise ValueError('Existing V5 plan differs')
    save_json(OUT/'plan.json', plan)
    done = {}
    for scene in scenes:
        folder = targets/scene
        ready = folder/'ready.json'
        if ready.is_file():
            row = json.loads(ready.read_text())
            if row['recipe'] != RECIPE or row['scene'] != scene or not all(
                    (folder/name).is_file() for name in ('new-f3d.npy','new-meta.npz','confidence.npy')):
                raise ValueError(f'{scene}: invalid V5 output')
            done[scene] = row
    def status(phase, **extra):
        save_json(OUT/'status.json', dict(recipe=RECIPE, phase=phase, completed=len(done),
                                        total=len(scenes), **extra))
    previous_status = OUT/'status.json'
    interrupted = json.loads(previous_status.read_text()).get('scene') if previous_status.exists() else None
    status('loading-teachers')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    thermal = ThermalGuard()
    joint = JointCalibration.from_file(adapter)
    (net, transform), encoder = load_frozen_model(), visual_encoder(Path('weights').resolve())
    fast = False
    errors_path = OUT/'errors.json'
    errors = json.loads(errors_path.read_text()) if errors_path.exists() else {}
    priority = [scene for scene in (interrupted, *errors) if scene in scenes]
    order = list(dict.fromkeys([*priority, *v4_plan['generation_order']]))
    for attempt in (1, 2):
        for scene in order:
            if scene in done:
                continue
            status('replaying', scene=scene, attempt=attempt, failures=len(errors))
            start = monotonic()
            source = V4/'targets'/scene
            try:
                thermal.check()
                with tempfile.TemporaryDirectory(prefix=f'{scene}-', dir=scratch) as temp:
                    recovered = recover_projection(scratch, scene) if attempt == 1 else None
                    work = recovered or capture_projection(
                        scene, Path(temp), V3/'geometry/train'/f'{scene}.npz', source,
                        ((net, transform), encoder), thermal, plan['frame_batch'])
                    for chunk in (4096, 2048, 1024, 512):
                        try:
                            host_accumulator = (v4_plan['counts'][scene] >= 350_000
                                                or 'out of memory' in errors.get(scene, '').lower())
                            confidence, row = calculate(scene, work, source, joint, chunk, fast=fast,
                                                        host_accumulator=host_accumulator)
                        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
                            if not is_oom(error) or chunk == 512:
                                raise
                        else:
                            break
                        release_cuda()
                folder = targets/scene
                folder.mkdir(exist_ok=True)
                for name in ('new-f3d.npy','new-meta.npz'):
                    link = folder/name
                    original = (source/name).resolve(strict=True)
                    if not link.is_symlink():
                        link.symlink_to(original)
                    if link.resolve() != original:
                        raise ValueError(f'{link}: unexpected shared V4 input')
                write_array(folder/'confidence.npy', confidence)
                row.update(scene=scene, recipe=RECIPE, seconds=monotonic()-start,
                           recovered_projection=recovered is not None, confidence_only=fast)
                save_json(folder/'ready.json',row)
            except (ValueError, AssertionError, OSError, torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
                if isinstance(error, torch.AcceleratorError) and not is_oom(error):
                    raise
                errors[scene] = str(error)
                save_json(OUT/'errors.json',errors)
                print(scene, type(error).__name__, str(error), flush=True)
            else:
                done[scene] = row
                if scene in errors:
                    del errors[scene]
                    save_json(OUT/'errors.json',errors)
                print(json.dumps(dict(completed=len(done),total=len(scenes),**row)),flush=True)
            torch.cuda.empty_cache()
    if len(done) != len(scenes):
        status('failed', failures=len(errors), errors=str(OUT/'errors.json'))
        raise RuntimeError(f'{len(scenes)-len(done)} scenes failed')
    save_json(targets/'summary.json',done)
    status('completed', vertices=sum(r['vertices'] for r in done.values()),
           measured=sum(r['measured'] for r in done.values()),
           changed=sum(r['changed'] for r in done.values()),
           semantic_metrics=str(V4/'teacher-metrics/summary.json'), **thermal.summary())


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'export.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception as error:
            path = OUT/'status.json'
            state = json.loads(path.read_text()) if path.is_file() else {}
            save_json(path, dict(state, phase='failed', error=str(error)))
            raise
