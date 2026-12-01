"""Extend the fixed ScanNetOnly weight ablation to more validation scans and labeled train rooms."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

import compare_v2_semantic_spaces as source
from evaluate_f3d_expanded import v1_target
from evaluate_f3d_weight_evidence import ARMS, VOCABS, score
from evaluate_v2_fused_targets import gpu
from evaluate_v2_fusion_policy import summarize_counts
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from sonata_full_data import DATASET, ROOT, ThermalGuard, save_json, split_lists
from sonata_teacher_readout import label_maps, train_ground_truth


def room(scene):
    return scene.split('_')[0]


def make_plan(splits, previous):
    used = {s for group in previous['cohorts'].values() for s in group}
    prior_full = {room(s) for s in previous['cohorts']['archive25']}
    additional = sorted(set(splits['val']) - used)
    rng = np.random.default_rng(931)
    train_rooms = defaultdict(list)
    for s in sorted(splits['train']):
        train_rooms[room(s)].append(s)
    train_pick = rng.choice(sorted(train_rooms), size=96, replace=False)
    train_scan = [str(rng.choice(train_rooms[r])) for r in train_pick]
    val_rooms = defaultdict(list)
    for s in additional:
        if room(s) not in prior_full:
            val_rooms[room(s)].append(s)
    val_pick = rng.choice(sorted(val_rooms), size=32, replace=False)
    val_full = {str(rng.choice(val_rooms[r])) for r in val_pick}
    train_full = set(rng.choice(train_scan, size=32, replace=False))
    return {
        'seed': 931,
        'train16': sorted(set(train_scan) - train_full),
        'train_full': sorted(train_full),
        'val16_added': sorted(set(additional) - val_full),
        'val_full_added': sorted(val_full),
    }


def scene_inputs(scene, split, all_views, models, thermal, temporary, reuse_train_mask=False, expansion_hook=None,
                 exact_v1_root=None, odise_cache=None, include_mesh_edges=False,
                 mask_projection=None, association_hook=None, validation_xyz=None, evidence_hook=None):
    frame_batches = (1,) if all_views and split == 'train' else (2, 1)
    for frame_batch in frame_batches:
        try:
            with tempfile.TemporaryFile(dir=temporary) as stream:
                evidence, captured, cameras, details = v1_target(
                    scene, models, thermal, None if all_views else 16, frame_batch,
                    frame_buffer=stream if all_views else None, split=split, reuse_train_mask=reuse_train_mask,
                    expansion_hook=expansion_hook, exact_v1_root=exact_v1_root, odise_cache=odise_cache,
                    include_mesh_edges=include_mesh_edges, mask_projection=mask_projection,
                    association_hook=association_hook, validation_xyz=validation_xyz, evidence_hook=evidence_hook)
                del captured
            return evidence, cameras, details
        except torch.cuda.OutOfMemoryError:
            if frame_batch == 1:
                raise
        torch.cuda.empty_cache()
        print(f'{scene}: retrying with one image per CUDA batch', flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = time.monotonic()
    work = args.out / 'scenes'
    work.mkdir(parents=True, exist_ok=True)
    previous_dir = source.FULL / 'teacher-metrics/v2-f3d-weight-evidence-scannet-only'
    previous = json.loads((previous_dir / 'config.json').read_text())
    selected = json.loads((previous_dir / 'selected-policy.json').read_text())
    splits = split_lists()
    plan = make_plan(splits, previous)
    cohorts = {k: plan[k] for k in ('train16', 'train_full', 'val16_added', 'val_full_added')}
    adapter_path = previous_dir / selected['weights']
    digest = sha256(adapter_path.read_bytes()).hexdigest()
    if digest != selected['weights_sha256']:
        raise ValueError('Selected ScanNetOnly adapter has changed')
    plan['adapter'] = str(adapter_path)
    plan['adapter_sha256'] = digest
    plan['arms'] = {k: list(v) for k, v in ARMS.items()}
    output_plan = args.out / 'plan.json'
    if output_plan.exists() and json.loads(output_plan.read_text()) != plan:
        raise ValueError('Prior results refer to a different scene or weight plan')
    save_json(output_plan, plan)
    manifest = [(scene, group) for group, scans in cohorts.items() for scene in scans]
    for scene, group in manifest:
        if scene not in splits[group.split('_')[0].rstrip('16')]:
            raise ValueError(f'{scene} is outside the requested official split')
    with np.load(adapter_path, allow_pickle=False) as z:
        adapter = tuple(gpu(z[key]) for key in ('lseg', 'maskclip', 'odise_native'))
    with np.load(source.FULL / 'eval-text-banks.npz', allow_pickle=False) as z:
        names = z['names20'].tolist() + z['names200'].tolist()
        subsets = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
        subsets['200'].update({k: z[k] for k in ('head', 'common', 'tail')})
    if list(dict.fromkeys(names)) != selected['anchor_names']:
        raise ValueError('ScanNet20/200 text bank has changed')
    native, _, _ = source.build_banks(names, [])
    queries = {'20': gpu(native[1][:20]), '200': gpu(native[1][20:])}
    thermal = ThermalGuard()
    models = (*load_frozen_model(), visual_encoder(Path('weights').resolve()))
    label_lookup = label_maps()
    results, errors = {}, {}
    for step, (scene, group) in enumerate(manifest, 1):
        split = 'train' if group.startswith('train') else 'val'
        all_views = 'full' in group
        path = work / f'{scene}.json'
        if path.exists():
            results[scene] = json.loads(path.read_text())
            if results[scene]['group'] != group:
                raise ValueError(f'{scene}: reused results are from a different cohort')
            print(f'{step}/{len(manifest)} {group} {scene} reused', flush=True)
            continue
        tick = time.monotonic()
        try:
            torch.cuda.reset_peak_memory_stats()
            data, cams, shape = scene_inputs(scene, split, all_views, models, thermal, args.out)
            if split == 'train':
                data['truth'], gt_source = train_ground_truth(scene, ROOT, label_lookup)
            else:
                gt_source = 'official-val'
            train_mask_replay = None
            if split == 'train' and all_views:
                with np.load(ROOT / 'train' / f'{scene}.npz', allow_pickle=False) as z:
                    train_mask_replay = {
                        'frames_exact': z['frames'].tolist() == shape['frames'],
                        'owner_exact': sha256(z['owner'].tobytes()).hexdigest() == shape['owner_sha256'],
                        'owner_difference_rate': float(np.mean(z['owner'] != data['owner'])),
                    }
            batch = 8192
            while True:
                try:
                    counts, stats = score(data, cams, adapter, queries, batch)
                except torch.cuda.OutOfMemoryError:
                    if batch <= 512:
                        raise
                    batch //= 2
                    torch.cuda.empty_cache()
                else:
                    break
            del data
            row = dict(counts=counts, stats=stats, group=group, shape=shape,
                       gt_source=gt_source, train_mask_replay=train_mask_replay,
                       seconds=time.monotonic()-tick, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            save_json(path, row)
            results[scene] = row
            print(f'{step}/{len(manifest)} {group} {scene} {len(shape["frames"])} frames {row["seconds"]:.1f}s', flush=True)
        except (ValueError, OSError, torch.cuda.OutOfMemoryError) as error:
            errors[scene] = str(error)
            save_json(args.out / 'errors.json', errors)
            print(f'{step}/{len(manifest)} {group} {scene} ERROR {error}', flush=True)
    old = {s: json.loads((previous_dir / 'scenes' / f'{s}.json').read_text())
           for c in previous['cohorts'].values() for s in c}
    groups = dict(cohorts)
    groups['train96'] = cohorts['train16'] + cohorts['train_full']
    groups['val_added170'] = cohorts['val16_added'] + cohorts['val_full_added']
    groups['val_all312'] = groups['val_added170'] + list(old)
    groups['val_all_views57'] = cohorts['val_full_added'] + previous['cohorts']['archive25']
    groups['val_16frame255'] = cohorts['val16_added'] + [
        s for c in ('new48', 'expanded48', 'unseen_room21') for s in previous['cohorts'][c]]
    records = results | old
    groups = {k: [s for s in v if s in records] for k, v in groups.items()}
    scores = {k: summarize_counts({s: records[s]['counts'] for s in v}, subsets, ARMS)
              for k, v in groups.items() if v}
    assert len(set(groups['val_all312'])) == len(groups['val_all312'])
    assert not set(groups['val_all312']) & set(groups['train96'])
    save_json(args.out / 'summary.json',
              dict(metrics=scores, cohorts=groups, errors=errors, seconds=time.monotonic()-start,
                   peak_mib=max((r['peak_mib'] for r in results.values()), default=0),
                   thermal=thermal.summary(), official_test_scenes=0))


if __name__ == '__main__':
    main()
