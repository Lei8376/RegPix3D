"""Measure additional semantic coverage against the completed V2 export."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from build_sonata_v1_data import frame_inputs
from evaluate_f3d_semantic_visibility import Completion, JointCalibration
from evaluate_v2_fused_targets import gpu
from export_dense import load_frozen_model
from export_sonata_v2_calibrated import load_subsets, retry
from sonata_full_data import ROOT, ThermalGuard, save_json
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth


ARMS = ('v2', 'plus_20cm', 'plus_relative_one_camera', 'plus_same_surface')
VOCABS = ('20', '200')


def read_json(path):
    return json.loads(path.read_text())


def choose_rooms(production):
    used = read_json(production / 'coverage-pilot/plan.json')['cohorts']
    used_trials = read_json(production / 'comparison-expanded/comparison-plan.json')['scenes']
    excluded = {s.split('_')[0] for s in (*used_trials, *used['choose16'], *used['confirm12'])}
    by_room = defaultdict(list)
    for scene in sorted(read_json(production / 'train-manifest.json')['scenes']):
        room = scene.split('_')[0]
        if room not in excluded:
            by_room[room].append(scene)
    rng = np.random.default_rng(28819)
    return [str(rng.choice(by_room[room])) for room in rng.choice(sorted(by_room), 32, replace=False)]


def add_counts(counts, predictions, ids, truth):
    for vocab in VOCABS:
        added = np.stack(confusion(predictions[vocab], truth[vocab][ids], int(vocab)))
        counts[vocab][1:] += added[1:]


def project_completion(completion, joint, ranges, filled=None, quantize=False):
    mask = np.zeros(len(completion.lookup), dtype=bool) if filled is None else filled.copy()
    pieces = []
    for band, camera_count in ranges:
        ids, pixel = completion.selected(band, camera_count)
        take = ~mask[ids]
        target = ids[take]
        mask[target] = True
        vectors = pixel[gpu(take)]
        labels = retry(lambda batch: classify_batches(vectors, batch, joint, convert=True, quantize=quantize))
        pieces.append((target, labels))
    return mask, pieces


def classify_batches(vectors, batch, joint, convert=False, quantize=False):
    result = {v: [] for v in VOCABS}
    for start in range(0, len(vectors), batch):
        part = vectors[start:start + batch]
        if convert:
            part = joint.pixel_only(part)
        if quantize:
            part = part.half().float()
        for vocab, out in joint.classify(part).items():
            result[vocab].append(out)
    return {v: np.concatenate(parts) if parts else np.empty(0, np.int16) for v, parts in result.items()}


def same_surface(xyz, normal, owner, candidate, seeds, vectors):
    if len(seeds) < 8 or not len(candidate):
        return candidate[:0], vectors[:0]
    normal = normal.astype(np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    distance, neighbor = cKDTree(xyz[seeds]).query(xyz[candidate], k=8, workers=2)
    source = seeds[neighbor]
    offset = xyz[candidate, None] - xyz[source]
    alignment = np.abs(np.einsum('nki,ni->nk', normal[source], normal[candidate]))
    tangent_distance = np.abs(np.einsum('nki,nki->nk', offset, normal[source]))
    local = (distance <= .075) & (alignment >= .92) & (tangent_distance <= .015)
    same_owner = owner[source] == owner[source[:, :1]]
    take = local[:, 0] & (np.sum(local & same_owner, axis=1) >= 3) & ~np.any(local & ~same_owner, axis=1)
    rows = candidate[take]
    refs = neighbor[take]
    eligible = local[take] & same_owner[take]
    pooled = []
    selected = []
    for start in range(0, len(rows), 1024):
        sl = slice(start, start + 1024)
        points = vectors[gpu(refs[sl])].float()
        unit = F.normalize(points, dim=-1)
        consistent = gpu(eligible[sl]) & ((unit * unit[:, :1]).sum(-1) >= .75)
        n = consistent.sum(1)
        keep = n >= 3
        selected.append(rows[sl][keep.cpu().numpy()])
        pooled.append((points[keep] * consistent[keep, :, None]).sum(1) / n[keep, None])
    return (np.concatenate(selected), torch.cat(pooled)) if selected else (rows, vectors[:0])


def run_scene(scene, production, models, thermal, joint, lookup):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    record = read_json(production / 'teacher-metrics/train' / f'{scene}.json')
    with np.load(production / 'pseudo-targets/train' / f'{scene}.npz', allow_pickle=False) as z:
        xyz, normal, known, owner, soft, uncertain, saved = (z[k] for k in (
            'coord', 'normal', 'known', 'owner', 'soft', 'uncertain', 'f3d_idx',
        ))
        use = known[saved] & ~uncertain[saved] & (soft[saved] >= .8) & (owner[saved] >= 0)
        seeds = saved[use]
        vectors = gpu(z['f3d'][use])
    truth, _ = train_ground_truth(scene, ROOT, lookup)
    completion = Completion(known, ranges={'15': .15, '20': .20, 'relative': np.inf})
    header = ROOT / 'assets/train' / scene / f'{scene}.sens-header'
    replay = frame_inputs(scene, xyz, header, None, *models, None, thermal, depth_hook=completion.observe)
    np.testing.assert_array_equal(replay[3], known)
    del replay
    baseline_policy = (('relative', 2), ('15', 1))
    filled, base = project_completion(completion, joint, baseline_policy)
    assert int(filled.sum()) == record['additional_visible']
    strict = {v: np.asarray(record['strict_only'][v]) for v in VOCABS}
    current = {v: np.asarray(record['all_vertices'][v]) for v in VOCABS}
    replayed = {v: a.copy() for v, a in strict.items()}
    for ids, predictions in base:
        add_counts(replayed, predictions, ids, truth)
    for v in VOCABS:
        np.testing.assert_array_equal(replayed[v][[0, 3]], current[v][[0, 3]])
        assert np.abs(replayed[v] - current[v]).max() <= 4, (scene, v, 'production completion differs')

    _, stored_base = project_completion(completion, joint, baseline_policy, quantize=True)
    new_pred = {}
    for arm, band in [('plus_20cm', '20'), ('plus_relative_one_camera', 'relative')]:
        _, pieces = project_completion(completion, joint, ((band, 1),), filled)
        new_pred[arm] = pieces[0]
    del completion
    new_ids, new_vectors = same_surface(xyz, normal, owner, np.flatnonzero(~known & ~filled), seeds, vectors)
    new_pred['plus_same_surface'] = new_ids, retry(lambda batch: classify_batches(new_vectors.float(), batch, joint))
    dense = {'v2': current}
    for arm, (ids, predictions) in new_pred.items():
        dense[arm] = {v: a.copy() for v, a in current.items()}
        add_counts(dense[arm], predictions, ids, truth)

    stored = {v: np.asarray(record['stored_f3d_vertices'][v]) for v in VOCABS}
    remaining_ids = []
    remaining_pred = {v: [] for v in VOCABS}
    for ids, predictions in stored_base:
        take = ~np.isin(ids, saved)
        remaining_ids.append(ids[take])
        for v in VOCABS:
            remaining_pred[v].append(predictions[v][take])
    remaining_ids = np.concatenate(remaining_ids)
    remaining_pred = {v: np.concatenate(parts) for v, parts in remaining_pred.items()}
    order = np.random.default_rng(int(scene[5:9]) * 100 + int(scene[-2:]) + 8781).permutation(len(remaining_ids))
    added_storage = {}
    for name, count in [('save_8192', max(0, 8192 - record['stored_extra'])), ('save_all', len(order))]:
        ids = order[:count]
        added_storage[name] = {}
        for v in VOCABS:
            added_storage[name][v] = stored[v] + np.stack(confusion(remaining_pred[v][ids], truth[v][remaining_ids[ids]], int(v)))
    return dict(dense={a: {v: x.tolist() for v, x in group.items()} for a, group in dense.items()},
                stored={a: {v: x.tolist() for v, x in group.items()} for a, group in {'v2': stored, **added_storage}.items()},
                newly_covered={a: len(ids) for a, (ids, _) in new_pred.items()},
                baseline_candidates=int(filled.sum()),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                seconds=time.monotonic() - started)


def summarize(records, subsets):
    boot = np.random.default_rng(6502).multinomial(len(records), np.full(len(records), 1 / len(records)), size=4000)
    output = {}
    for scope in ('dense', 'stored'):
        output[scope] = {}
        for v in VOCABS:
            data = {a: np.asarray([r[scope][a][v] for r in records]) for a in records[0][scope]}
            output[scope][v] = {}
            for part, subset in subsets[v].items():
                arm_metrics = {}
                for a, per_scene in data.items():
                    arm_metrics[a] = metrics(per_scene.sum(0), subset)
                    pooled = (boot @ per_scene.reshape(len(records), -1)).reshape(-1, 4, int(v))
                    gt, pred, tp, _ = pooled.transpose(1, 0, 2)
                    valid = (gt > 0) & subset
                    iou = (tp / np.maximum(gt + pred - tp, 1) * valid).sum(1) / np.maximum(valid.sum(1), 1)
                    if a == 'v2':
                        base_iou = iou
                    else:
                        arm_metrics[a]['delta_mIoU95'] = (100 * np.percentile(iou - base_iou, [2.5, 97.5])).tolist()
                output[scope][v][part] = arm_metrics
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('production', type=Path)
    args = parser.parse_args()
    production = args.production
    out = production / 'coverage-expansion-32'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    scenes = choose_rooms(production)
    current_limit = read_json(production / 'export-plan.json')['additional_point_cap']
    save_json(out / 'plan.json', {'scenes': scenes, 'arms': ARMS,
                                 'new_projection': 'only vertices with neither strict nor V2 completion coverage',
                                 'stored_limits': [current_limit, 8192, 'all current accepted']})
    joint = JointCalibration.from_file(production / 'joint-projection.npz')
    models = load_frozen_model()
    thermal = ThermalGuard()
    lookup = label_maps()
    _, subsets = load_subsets()
    rows = []
    for i, scene in enumerate(scenes, 1):
        path = out / 'scenes' / f'{scene}.json'
        if path.is_file():
            row = read_json(path)
        else:
            row = run_scene(scene, production, models, thermal, joint, lookup)
            save_json(path, row)
        rows.append(row)
        print(f'{i}/{len(scenes)} {scene} {row["seconds"]:.1f}s {row["newly_covered"]}', flush=True)
    counts = {a: sum(r['newly_covered'][a] for r in rows) for a in ARMS[1:]}
    production_records = [read_json(p) for p in (production / 'teacher-metrics/train').glob('scene*.json')]
    extra = {str(c): sum(min(r['additional_visible'], c) - r['stored_extra'] for r in production_records)
             for c in (8192, 16384)}
    extra['all'] = sum(r['additional_visible'] - r['stored_extra'] for r in production_records)
    save_json(out / 'summary.json', {'scenes': scenes, 'metrics': summarize(rows, subsets),
                                    'newly_covered': counts, 'peak_mib': max(r['peak_mib'] for r in rows),
                                    'full_set_estimated_storage': {k: {'extra_points': v, 'bytes': v * (768 * 2 + 4)}
                                                                   for k, v in extra.items()}})


if __name__ == '__main__':
    main()
