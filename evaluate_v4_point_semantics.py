"""Evaluate native per-point features on fixed all-view V4 A memberships."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_core_probe import load_frames, load_pixel_banks
from evaluate_v4_threshold_sweep import keys, native_truth, projected_masks
from sonata_full_data import save_json


VOCABS = ('20', '200')
ARMS = ('lseg', 'odise', 'point_equal', 'point_calibrated', 'pool_equal', 'old_a_label')


def region_observations(rows, pools, point_masks, camera_by_query):
    positions, queries = [], []
    offsets = np.r_[0, np.cumsum([len(ids) for ids in rows])]
    for start, ids, pool in zip(offsets, rows, pools):
        for query in pool:
            _, positions_in_a, _ = np.intersect1d(ids, point_masks[query], assume_unique=True,
                                                  return_indices=True)
            if len(positions_in_a):
                positions.append((positions_in_a + start).astype(np.int32))
                queries.append(np.full(len(positions_in_a), query, np.int32))
    if not positions:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    point_rows = np.concatenate(positions)
    query_ids = np.concatenate(queries)
    order = np.argsort(point_rows, kind='stable')
    point_rows, query_ids = point_rows[order], query_ids[order]
    _, cam = np.unique(camera_by_query, return_inverse=True)
    groups = 1 + int(cam.max())
    bins = point_rows.astype(np.int64) * groups + cam[query_ids]
    weights = (1. / np.bincount(bins)[bins]).astype(np.float32)
    return point_rows, query_ids, weights


def sum_region_observations(source, observation, start, stop):
    device = source.device
    point_rows, query_ids, weights = observation
    left, right = np.searchsorted(point_rows, (start, stop))
    acc = torch.zeros((stop-start, source.shape[1]), device=device, dtype=source.dtype)
    for s in range(left, right, 32768):
        e = min(s+32768, right)
        query = torch.as_tensor(query_ids[s:e], device=device)
        weight = torch.as_tensor(weights[s:e], device=device, dtype=source.dtype)
        rows = torch.as_tensor(point_rows[s:e]-start, device=device, dtype=torch.long)
        acc.index_add_(0, rows, source[query]*weight[:, None])
    return acc


def load_region_sources(base, scene, frames):
    clip, native = [], []
    for frame in frames:
        with np.load(base/'maskclip'/f'{scene}_{frame.name}.npz', allow_pickle=False) as z:
            feature = z['maskclip'].astype(np.float32)
        if feature.shape != (len(frame.embeddings), 768) or not np.isfinite(feature).all():
            raise ValueError(f'ODISE MaskCLIP shape mismatch {scene}/{frame.name}')
        clip.append(feature)
        native.append(frame.embeddings)
    return torch.as_tensor(np.concatenate((np.concatenate(clip), np.concatenate(native)), axis=1),
                           device='cuda', dtype=torch.float32)


def points_to_common(joint, pixel_sum, ids, observation, source, offsets, batch):
    device = pixel_sum.device
    pixel_ids = torch.as_tensor(ids, device=device)
    point_rows = observation[0]
    pred = {arm: {n: np.full(len(ids), -1, np.int16) for n in VOCABS}
            for arm in ('lseg', 'odise', 'point_equal', 'point_calibrated')}
    # Accumulate the equal-fusion vector over each A for a matched pooling control.
    groups = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    pooled = torch.zeros((len(offsets)-1, joint.queries['20'].shape[1]), device=device)
    have = np.bincount(point_rows, minlength=len(ids)) > 0
    start = 0
    retries = 0
    while start < len(ids):
        stop = min(start + batch, len(ids))
        try:
            acc = sum_region_observations(source, observation, start, stop)
            clip, native = (F.normalize(x, dim=1) for x in acc.split((768, 256), dim=1))
            ls_in = F.normalize(pixel_sum[pixel_ids[start:stop]], dim=1)
            active = torch.as_tensor(have[start:stop], device=device)
            ls, od20, od200 = joint.terms(ls_in, clip, native, active)
            od = od20 + od200
            ls_unit, od_unit = F.normalize(ls, dim=1), F.normalize(od, dim=1)
            equal = torch.where(active[:, None], (ls_unit + od_unit) / 2, ls_unit)
            calibrated = ls + (.5**1.55)*od20 + 4.*od200
            for arm, feature in (('lseg', ls), ('odise', od), ('point_equal', equal),
                                 ('point_calibrated', calibrated)):
                for n, labels in joint.classify(feature).items():
                    pred[arm][n][start:stop] = labels
            group = torch.as_tensor(groups[start:stop], dtype=torch.long, device=device)
            pooled.index_add_(0, group, equal)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch//2)
            retries += 1
            torch.cuda.empty_cache()
            continue
        start = stop
    for n in VOCABS:
        pred['odise'][n][~have] = -1
    pred['pool_equal'] = {n: labels[groups] for n, labels in joint.classify(pooled).items()}
    return pred, have, retries


def tally(y, both, subset, pred):
    mask = both & subset
    comparable = mask & (y >= 0)
    disagrees = pred['lseg'] != pred['odise']
    conflict_valid = comparable & disagrees
    result = dict(memberships=int(subset.sum()), both=int(mask.sum()), labeled=int(comparable.sum()),
                  disagreement_all=int((mask & disagrees).sum()),
                  disagreement_labeled=int(conflict_valid.sum()))
    correct = {arm: pred[arm] == y for arm in ARMS}
    result.update({arm: int((comparable & labels).sum()) for arm, labels in correct.items()})
    for arm in ('lseg', 'odise', 'point_equal', 'pool_equal'):
        result[arm+'_correct_when_conflict'] = int((conflict_valid & correct[arm]).sum())
    result['neither_teacher_correct_when_conflict'] = int((conflict_valid & ~correct['lseg']
                                                            & ~correct['odise']).sum())
    result['lseg_better_than_equal'] = int((comparable & correct['lseg'] & ~correct['point_equal']).sum())
    result['equal_better_than_lseg'] = int((comparable & ~correct['lseg'] & correct['point_equal']).sum())
    return result


def summarize(counts):
    n = counts['labeled']
    conflict = counts['disagreement_labeled']
    return dict(**counts,
                conflict_rate=counts['disagreement_all']/counts['both'] if counts['both'] else None,
                accuracy={arm: counts[arm]/n if n else None for arm in ARMS},
                conflict_accuracy={arm: counts[arm+'_correct_when_conflict']/conflict if conflict else None
                                   for arm in ('lseg','odise','point_equal','pool_equal')})


@torch.inference_mode()
def run(scene, base, evidence, validation_root, joint, output, batch):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    stage = evidence / scene
    meta = json.loads((stage/'capture.json').read_text())
    frames = load_frames(stage, meta)
    entries = keys(frames)
    points = projected_masks(frames, entries)
    cams = np.asarray([frames[i].camera for i, _ in entries])
    source = load_region_sources(base, scene, frames)
    with np.load(base/scene/'all_views/predictions.npz', allow_pickle=False) as z:
        arrays = dict(z)
    assert np.array_equal(arrays['query_frame'], [frames[i].name for i, _ in entries])
    assert np.array_equal(arrays['query_index'], [q for _, q in entries])
    rows, pools, cores, shape = [
        np.split(arrays[k], arrays[k+'_offsets'][1:-1]) for k in ('points','pool','core','shape_points')
    ]
    ids = arrays['points']
    offsets = arrays['points_offsets']
    subsets = {}
    subsets['core'] = np.concatenate([np.isin(pts, seeds) for pts, seeds in zip(rows, cores)])
    subsets['lseg_added'] = np.concatenate([~np.isin(pts, g) for pts, g in zip(rows, shape)])
    subsets['all'] = np.ones_like(ids, dtype=bool)
    subsets['retained_non_core'] = ~subsets['core'] & ~subsets['lseg_added']
    subsets['strong_lseg_added'] = subsets['lseg_added'] & np.repeat(arrays['confidence'] == 'strong', np.diff(offsets))
    observation = region_observations(rows, pools, points, cams)
    banks = load_pixel_banks(frames, meta['vertices'], stage)
    if not np.all(banks[-1].any(axis=0)[ids]):
        raise ValueError(f'{scene}: Expected LSeg observation for every tested point')
    pix = banks[2]
    del banks
    pred, have, retries = points_to_common(joint, pix, ids, observation, source, offsets, batch)
    pred['old_a_label'] = {n: np.repeat(arrays[f'pred{n}'], np.diff(offsets)) for n in VOCABS}

    # Freeze every readout before opening validation GT.
    with np.load(validation_root/f'{scene}.npz', allow_pickle=False) as z:
        actual = {n: z[f'truth{n}'][ids] for n in VOCABS}
        xyz = z['coord']
    gt, _ = native_truth(meta, xyz)
    true_added = np.zeros(len(ids), bool)
    for start_j, stop_j, geometry in zip(offsets[:-1], offsets[1:], shape):
        labels = gt[geometry]
        counts = np.bincount(labels[labels >= 0])
        if len(counts) and counts.max() * 2 >= counts.sum():
            true_added[start_j:stop_j] = gt[ids[start_j:stop_j]] == counts.argmax()
    subsets['lseg_added_in_target_instance'] = subsets['lseg_added'] & true_added
    counts = {n: {subset: tally(actual[n], have, mask, {arm: pred[arm][n] for arm in ARMS})
                  for subset, mask in subsets.items()} for n in VOCABS}
    save = dict(ids=ids, offsets=offsets, odise_supported=have,
                **{f'truth_{n}': a for n, a in actual.items()}, **subsets)
    save.update({f'{arm}_{n}': p[n] for arm, p in pred.items() for n in VOCABS})
    np.savez_compressed(output/f'{scene}.npz', **save)
    return dict(scans=len(frames), regions=len(rows), unique_lseg_additions=len(np.unique(ids[subsets['lseg_added']])),
                peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                seconds=time.monotonic()-start, oom_retries=retries,
                counts={n: {k: summarize(v) for k, v in groups.items()} for n, groups in counts.items()}), counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--evidence', type=Path, required=True)
    cli.add_argument('--v3', type=Path, default=Path('/data/datasets/sonata-v3'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--batch', type=int, default=8192)
    cli.add_argument('scenes', nargs='+')
    args = cli.parse_args()
    if args.batch < 1:
        cli.error('--batch must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    joint = JointCalibration.from_file(args.v3/'inputs/joint-projection.npz')
    results = {}
    combined = {n: {} for n in VOCABS}
    for scene in args.scenes:
        results[scene], raw = run(scene, args.base, args.evidence, args.v3/'validation',
                                  joint, args.out, args.batch)
        for n, groups in raw.items():
            for key, cells in groups.items():
                combined[n].setdefault(key, Counter()).update(cells)
        print(scene, f'{results[scene]["seconds"]:.2f}s, peak {results[scene]["peak_cuda_mib"]:.0f} MiB', flush=True)
        torch.cuda.empty_cache()
    results['pooled_scenes'] = {n: {k: summarize(v) for k, v in groups.items()} for n, groups in combined.items()}
    save_json(args.out/'summary.json', results)


if __name__ == '__main__':
    main()
