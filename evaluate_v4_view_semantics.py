"""Ablate V4 view-aware semantic selection on paired ScanNet training cohorts.

This pilot freezes first-pass geometry and does not write production targets.
The two cohorts use the existing local research scene manifests.
"""

from project_paths import V3_ROOT, V4_ROOT

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse.csgraph import dijkstra
import torch
from torch.nn.functional import normalize

import build_sonata_v1_data as src
import prepare_v4_evidence_stream as sweep_capture
from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_b_merge_and_fill import mesh_distances
from evaluate_v4_point_or_b import choose_consensus, per_camera_observations, point_field, prepare_point_context
from evaluate_v4_point_semantics import sum_region_observations
from evaluate_v4_threshold_sweep import load_scene
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from sonata_full_data import DATASET, ThermalGuard, save_json
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth
from sweep_v4_point_confidence_weights import projection_carriers
from v4_view_semantics import calibrated_semantics, choose_region_semantics, outside_witnesses, regional_strength


V3 = V3_ROOT
V4 = (V4_ROOT / 'full')
VOCABS = ('20', '200')
ARMS = (
    'v3', 'v4', 'base', 'C_rank_views', 'C_semantics', 'A_rank_views',
    'A_semantics', 'outside_semantics', 'all_points', 'all_points_rank_views',
)


def capture_with_masks(s, folder, net, transform, encoder, guard, grey):
    frame_inputs = sweep_capture.frame_inputs
    sample = src.grid_features
    uv = None
    path = folder / 'weak-observations'
    path.mkdir()
    cams = defaultdict(list)
    records = {}

    def grid(*a, **kw):
        nonlocal uv
        uv = a[1]
        return sample(*a, **kw)

    def record(name, camera, ids, strict, loose, err, features):
        use = grey[ids] & loose & (err <= 0.2)
        if not use.any():
            return
        dest = path / f'{name}.npz'
        q = np.full(int(use.sum()), -1, np.int16)
        cache = src.DATASET.parent / 'odise_features' / s / f'{name}_odise.npz'
        with np.load(cache, allow_pickle=False) as z:
            masks = z['masks']
            u, v = np.rint(uv[use]).astype(np.int64).T
            if len(masks):
                hit = masks[:, v, u].astype(bool)
                valid = hit.any(0)
                q[valid] = hit[:, valid].argmax(0)
        np.savez(dest, ids=ids[use], err=err[use].astype(np.float32), features=features[use].half().cpu().numpy(), query=q)
        cams[camera].append(dest)
        records[name] = dest

    def hook(*a, **kw):
        return frame_inputs(*a, **dict(kw, depth_hook=record))
    src.grid_features = grid
    sweep_capture.frame_inputs = hook
    try:
        capture(s, folder, net, transform, encoder, guard, reference_geometry=V3 / 'geometry/train' / f'{s}.npz', frame_batch=4, prefetch_io=True)
    finally:
        src.grid_features = sample
        sweep_capture.frame_inputs = frame_inputs
    return (cams, records)


def context_at(s, folder, index, meta, xyz, frames, seen, path, joint):
    regs, _ = index.schedule(first_only=False)
    data = region_arrays(regs, index, False, seen)
    return (prepare_point_context(s, folder, path, joint, prepared=(meta, frames, data, index.point_masks), geometry=(xyz, index.graph), pixel_stats=index.banks[2:]), sum((r.confidence == 'strong' for r in regs)))


def weak_reobservations(cameras, grey):
    ids = np.flatnonzero(grey)
    ix = np.full(len(grey), -1, np.int32)
    ix[ids] = np.arange(len(ids))
    m = len(ids)
    sums = torch.zeros((m, 512), device='cuda')
    pooled = torch.zeros_like(sums)
    count = np.zeros(m, np.int16)
    minerror = np.full(m, np.inf, np.float32)
    for _, files in sorted(cameras.items()):
        sums.zero_()
        has = np.zeros(m, bool)
        for path in files:
            with np.load(path, allow_pickle=False) as d:
                p = ix[d['ids']]
                e = d['err']
                x = torch.as_tensor(d['features'], device='cuda').float()
            w = torch.as_tensor(np.exp(-e / 0.1), device='cuda')
            sums.index_add_(0, torch.as_tensor(p, device='cuda', dtype=torch.long), normalize(x, dim=1) * w[:, None])
            minerror[p] = np.minimum(minerror[p], e)
            has[p] = True
        pos = np.flatnonzero(has)
        pooled[pos] += normalize(sums[pos], dim=1)
        count += has
    cosine = pooled.norm(dim=1).cpu().numpy() / np.maximum(count, 1)
    eligible = (count >= 2) & (cosine >= 0.85) & (minerror <= 0.12)
    return (ids[eligible], normalize(pooled[eligible], dim=1), count[eligible], cosine[eligible])


def readout(joint, vectors, ids=None):
    n = len(vectors) if ids is None else len(ids)
    result = {m: np.empty(n, np.int16) for m in VOCABS}
    for start in range(0, n, 8192):
        sl = slice(start, start + 8192)
        x = vectors[sl] if ids is None else vectors[ids[sl]]
        for m, p in joint.classify(x).items():
            result[m][sl] = p
    return result


def assess(joint, field, truth, axes):
    p = readout(joint, field)
    counts = {n: np.stack(confusion(p[n], truth[n], int(n))) for n in VOCABS}
    domains = {}
    for n, y in truth.items():
        domains[n] = {k: np.stack(confusion(p[n][u], y[u], int(n))) for k, u in axes.items()}
    return (p, counts, domains)


def camera_centers(scene, frames):
    pose = DATASET / 'scannet_2d' / scene / 'pose'
    return np.stack([np.loadtxt(pose / f'{frame.name}.txt')[:3, 3] for frame in frames]).astype(np.float32)


def scene_arms(scene, ctx, index, normals, joint, cams, records, y):
    n = len(ctx['xyz'])
    v = ctx['verts']
    visible = ctx['visible']
    orig, arc, _, _ = point_field(ctx, joint)
    geometric_C = visible & (arc['confidence'] >= 0.65)
    grey = ~visible
    red = visible.copy()
    vis = np.flatnonzero(visible)
    if geometric_C.any():
        d = dijkstra(mesh_distances(ctx['graph'][vis][:, vis], ctx['xyz'][vis]), indices=np.flatnonzero(geometric_C[vis]), directed=False, min_only=True, limit=0.3)
        red[vis] = d > 0.3
    old = choose_consensus(ctx['ids'], v, ctx['native'], ctx['camera_seen'], ctx['kind'], ctx['agreement'], None)
    previous = per_camera_observations(v, ctx['ids'], old['keep'], ctx['observation'], ctx['camera'], n)
    centers = camera_centers(scene, ctx['frames'])
    pick, ranked = choose_region_semantics(ctx, normals, centers)
    w = np.bincount(ranked[0], weights=ranked[2], minlength=len(v))
    pixel_concentration = (index.banks[2].norm(dim=1).cpu().numpy() / np.maximum(ctx['camera_count'], 1)).clip(0, 1)
    by_c = geometric_C[v]
    now = ~pick['unresolved'] & (pick['cameras'] >= 2)
    eligible_A = now | ~pick['unresolved'] & ~old['unresolved'] & (pick['cameras'] > 0)
    proposals = torch.empty((len(v), 768), device='cuda')
    neutral = torch.empty_like(proposals)
    for start in range(0, len(v), 4096):
        stop = min(start + 4096, len(v))
        sl = slice(start, stop)
        ids = v[sl]
        prev = sum_region_observations(ctx['source'], previous, start, stop)
        keep = ~old['unresolved'][sl]
        if keep.any():
            orig[ids[keep]] = calibrated_semantics(joint, ctx['pixel'][ids[keep]], prev[keep])
        source = sum_region_observations(ctx['source'], ranked, start, stop)
        consistency = (source[:, 768:].norm(dim=1) / torch.as_tensor(np.maximum(w[sl], 1e-08), device='cuda', dtype=torch.float32)).clamp(0, 1)
        pix_agree = torch.as_tensor(pixel_concentration[ids], device='cuda', dtype=torch.float32)
        value = calibrated_semantics(joint, ctx['pixel'][ids], source, regional_strength(pix_agree, consistency)[:, None])
        proposals[sl] = value
        neutral[sl] = calibrated_semantics(joint, ctx['pixel'][ids], source)
    carrier = projection_carriers(ctx['xyz'], ctx['graph'], visible)
    no = np.flatnonzero(grey)
    orig[no] = orig[carrier[no]]
    grey_ids, grey_px, _, _ = weak_reobservations(cams, grey)
    outside = np.flatnonzero(visible & ~ctx['all_a'])
    witness, raw, conf = outside_witnesses(ctx, normals, centers, np.union1d(grey_ids, outside), records)
    v_open = witness[visible[witness]]
    lookup = np.full(n, -1, np.int32)
    lookup[grey_ids] = np.arange(len(grey_ids))
    gpitch = joint.pixel_only(grey_px)
    has = np.isin(grey_ids, witness)
    target = witness[grey[witness]]
    if len(target):
        q = calibrated_semantics(joint, grey_px[lookup[target]], raw[grey[witness]], 0.65)
        gpitch[lookup[target]] = q
    vpitch = calibrated_semantics(joint, ctx['pixel'][v_open], raw[visible[witness]], 0.65)
    dt = {arm: {} for arm in ARMS[2:]}
    group = {}
    axes = {'C': geometric_C, 'red': red, 'grey': grey, 'visible_other': visible & ~geometric_C & ~red}
    base, target_counts, D = assess(joint, orig, y, axes)
    dt['base'] = target_counts
    group['base'] = D
    for arm in ARMS[3:]:
        field = orig.clone()
        if arm in ('C_rank_views', 'C_semantics', 'A_rank_views', 'A_semantics', 'all_points', 'all_points_rank_views'):
            use = eligible_A & (by_c if arm.startswith('C_') else True)
            field[v[use]] = (neutral if arm.endswith('rank_views') else proposals)[use]
        if arm in ('outside_semantics', 'all_points', 'all_points_rank_views'):
            field[v_open] = 0.55 * field[v_open] + 0.45 * normalize(vpitch, dim=1) * field[v_open].norm(dim=1, keepdim=True)
        field[no] = field[carrier[no]]
        if arm in ('outside_semantics', 'all_points', 'all_points_rank_views'):
            old_g = field[grey_ids]
            field[grey_ids] = 0.45 * old_g + 0.55 * normalize(gpitch, dim=1) * old_g.norm(dim=1, keepdim=True)
        _, dt[arm], group[arm] = assess(joint, field, y, axes)
        del field
    stats = dict(intersection=int(np.count_nonzero(np.bincount(ctx['ids'], minlength=n) > 1)), high=int(geometric_C.sum()), changed_winner=int(np.count_nonzero(pick['chosen'] != old['chosen'])), selected_A=int(eligible_A.sum()), outside_visible=len(outside), outside_has_own_mask=len(v_open), grey=len(no), grey_reobservation=len(grey_ids), grey_has_own_mask=int(has.sum()))
    return (dt, group, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("diagnostic", "confirmation"), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or V4 / "teacher-metrics" / f"view-semantics-{args.cohort}.json"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    diag = json.loads((V4 / 'teacher-metrics/residual-mask-common-tail.json').read_bytes())['scenes']
    confirmation = json.loads((V4 / 'teacher-metrics/independent-evidence-confirmation.json').read_bytes())['scenes']
    scenes = diag if args.cohort == 'diagnostic' else confirmation[:8]
    joint = JointCalibration.from_file(V3 / 'inputs/joint-projection.npz')
    maps = label_maps()
    guard = ThermalGuard()
    groups = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
    with np.load(V3 / 'inputs/eval-text-banks.npz', allow_pickle=False) as z:
        groups['200'].update({k: z[k] for k in ('head', 'common', 'tail')})
    net, transform = load_frozen_model()
    encoder = visual_encoder(Path('weights').resolve())
    total = {a: {m: np.zeros((4, int(m)), np.int64) for m in VOCABS} for a in ARMS}
    area = {a: {m: defaultdict(lambda size=int(m): np.zeros((4, size), np.int64)) for m in VOCABS} for a in ARMS[2:]}
    report = dict(scenes=scenes, split='official train', cohort=args.cohort, by_scene={}, setup='frozen geometry A; query-free ray quality based on view distance/surface normal; choose regional hypothesis before composing point field')
    for i, scene in enumerate(scenes, 1):
        start = time.monotonic()
        truth, _ = train_ground_truth(scene, V3 / 'geometry', maps)
        with np.load(V4 / 'targets' / scene / 'new-meta.npz', allow_pickle=False) as z:
            grey = z['unobserved']
            normals = z['normal']
        with tempfile.TemporaryDirectory(prefix='view-semantics-', dir=V4 / 'staging') as tmp:
            work = Path(tmp)
            net.cuda()
            encoder.cuda()
            cams, files = capture_with_masks(scene, work, net, transform, encoder, guard, grey)
            net.cpu()
            encoder.cpu()
            torch.cuda.empty_cache()
            stage, meta, xyz, frames, _, seen = load_scene(work / 'evidence', scene, dict(anchor_seed=374, anchors=1))
            try:
                index = SceneAnchors(stage, xyz, frames, indexed=True, indexed_proposals=True, prefetch_io=True)
            except torch.cuda.OutOfMemoryError:
                index = None
            if index is None:
                gc.collect()
                torch.cuda.empty_cache()
                index = SceneAnchors(stage, xyz, frames, indexed=True, indexed_proposals=True, prefetch_io=True, bank_device='cpu')
            ctx, _ = context_at(scene, work, index, meta, xyz, frames, seen, stage, joint)
            counts, domains, stats = scene_arms(scene, ctx, index, normals, joint, cams, files, truth)
            del ctx, index
        counts['v3'] = json.loads((V3 / 'teacher-metrics/train' / f'{scene}.json').read_bytes())['counts']
        counts['v4'] = json.loads((V4 / 'teacher-metrics/scenes' / f'{scene}.json').read_bytes())['counts']['full']
        stats['seconds'] = time.monotonic() - start
        for a, x in counts.items():
            for m, v in x.items():
                total[a][m] += v
        for a, x in domains.items():
            for m, z in x.items():
                for key, v in z.items():
                    area[a][m][key] += v
        report['by_scene'][scene] = dict(stats=stats, counts={a: {m: np.asarray(v).tolist() for m, v in x.items()} for a, x in counts.items()})
        report['completed'] = i
        report['metrics'] = {a: {m: {g: metrics(v, mask) for g, mask in groups[m].items()} for m, v in x.items()} for a, x in total.items()}
        report['area_counts'] = {a: {m: {k: v.tolist() for k, v in z.items()} for m, z in x.items()} for a, x in area.items()}
        save_json(output, report)
        torch.cuda.empty_cache()
        print(i, scene, stats, {a: [round(report['metrics'][a][m]['all']['mIoU'], 3) for m in VOCABS] for a in ARMS}, flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
