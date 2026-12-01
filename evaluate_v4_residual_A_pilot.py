"""Test local A evidence and weak masks on strictly visible points outside all first-pass A."""

import argparse
from pathlib import Path
import json

import numpy as np
from scipy.sparse.csgraph import connected_components
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_A_direct_weight_sweep import INTERSECTION_POOL
from evaluate_v4_A_pool_and_overlap import CHUNK, overlap_vectors, prototype_inputs, report_metrics
from evaluate_v4_A_prototype_pooling import point_sources
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_odise_point_and_surface import local_surface_graph, point_variants
from evaluate_v4_outside_A_semantics import apply_gray_completion, with_neighbors
from evaluate_v4_point_or_b import LOCAL_FILL_SHARE, choose_consensus, local_uncovered, prepare_point_context
from evaluate_v4_selected_holdout import score_labels
from evaluate_v4_threshold_sweep import load_scene, native_truth
from evaluate_v4_view_semantics import V3, VOCABS, readout
from sonata_full_data import save_json, save_npz
from sonata_teacher_readout import label_maps, train_ground_truth
from v4_overlap_confidence import overlap_confidence


MIN_SHARED = 20
RESIDUAL_OVERLAP = .25
ODISE_COSINE = .65
RESIDUAL_BLEND = .25


def residual_regions(index, outside, min_points):
    original = index.point_masks
    cropped = [points[outside[points]] for points in original]
    eligible = np.asarray([len(points) >= min_points for points in cropped])
    embeddings = np.concatenate([f.embeddings for f in index.frames])
    claimed = np.zeros_like(outside)
    result = []
    masks_with_shared_points = 0
    for q in np.flatnonzero(eligible):
        seed = cropped[q][~claimed[cropped[q]]]
        if len(seed) < min_points:
            continue
        own_view = index.frames[index.entry_frames[q]]
        hits = index.intersection_counts(seed)
        rivals = np.flatnonzero(eligible & (hits >= min_points) & (index.cameras != index.cameras[q]))
        masks_with_shared_points += bool(len(rivals))
        similar = embeddings[rivals] @ embeddings[q] >= ODISE_COSINE
        evidence = []
        for r in rivals[similar]:
            other = cropped[r][~claimed[cropped[r]]]
            shared = np.intersect1d(seed, other, assume_unique=True)
            if len(shared) < min_points:
                continue
            view = index.frames[index.entry_frames[r]]
            visible_seed = (view.lookup[seed] >= 0).sum()
            visible_other = (own_view.lookup[other] >= 0).sum()
            overlap = len(shared)/max(visible_seed, visible_other)
            if overlap >= RESIDUAL_OVERLAP:
                evidence.append(shared)
        if not evidence:
            continue
        supported = np.unique(np.concatenate(evidence))
        count, components = connected_components(index.graph[supported][:, supported], directed=False)
        sizes = np.bincount(components, minlength=count)
        for group in np.flatnonzero(sizes >= min_points):
            points = supported[components == group]
            claimed[points] = True
            result.append((q, points))
    single_claimed = claimed.copy()
    single = []
    for q in sorted(np.flatnonzero(eligible), key=lambda q: -len(cropped[q])):
        points = cropped[q][~single_claimed[cropped[q]]]
        if len(points) < min_points:
            continue
        count, components = connected_components(index.graph[points][:, points], directed=False)
        sizes = np.bincount(components, minlength=count)
        for group in np.flatnonzero(sizes >= min_points):
            piece = points[components == group]
            single_claimed[piece] = True
            single.append((q, piece))
    return result, claimed, single, single_claimed & ~claimed, dict(
        eligible_masks=int(eligible.sum()), masks_with_shared_points=masks_with_shared_points)


def blend_regions(field, regions):
    updated = field.clone()
    for _, points in regions:
        raw = field[points]
        unit = normalize(raw, dim=1)
        prototype = normalize(unit.mean(0), dim=0)
        updated[points] = ((1-RESIDUAL_BLEND)*unit + RESIDUAL_BLEND*prototype)*raw.norm(dim=1, keepdim=True)
    return updated


def region_purity(regions, instance, point_masks):
    correct = scored = 0
    for q, points in regions:
        seed = instance[point_masks[q]]
        tally = np.bincount(seed[seed>=0])
        known = instance[points]
        if len(tally) and tally.max() >= .65*tally.sum():
            scored += int((known>=0).sum())
            correct += int((known==tally.argmax()).sum())
    return scored, correct


def load_selected_semantics(scene, cache, joint, *, return_evidence=False, chunk=CHUNK,
                            geometry_root=V3, compact=False, audit_path=None,
                            full_projection_match=False, keep_point_values=False, source_probe=None,
                            scheduled=None, region_gain=None, completion_probe=None, comparison_pools=(),
                            confidence_only=False):
    if scheduled is not None and (audit_path is not None or full_projection_match):
        raise ValueError('Precomputed regions cannot be scheduled a second time')
    if scheduled is None:
        evidence, meta, xyz, frames, _, seen = load_scene(
            cache/'evidence', scene, dict(anchor_seed=374, anchors=1))
        idx = SceneAnchors(evidence, xyz, frames, indexed=True, indexed_proposals=True,
                           bank_device='cpu', prefetch_io=True,
                           bank_file=cache/'camera-banks.f16' if compact else None)
        trace = [] if audit_path is not None else None
        regions, _ = idx.schedule(first_only=False, trace=trace, full_projection_match=full_projection_match)
    else:
        idx, meta, seen, regions = scheduled
        evidence, xyz, frames = cache/'evidence'/scene, idx.xyz, idx.frames
    core = np.concatenate([np.isin(r.points, r.core) for r in regions])
    prepared = (meta, frames, region_arrays(regions, idx, False, seen), idx.point_masks)
    if audit_path is not None:
        arrays = prepared[2].copy()
        arrays['residual'] = np.asarray([r.residual for r in regions], bool)
        arrays['query_camera'] = idx.cameras
        arrays['anchor_entry'] = np.asarray([r.anchor for r in regions], np.int32)
        for name, rows in (('seed', [s for s, _ in trace]), ('strong', [m for _, m in trace]),
                           ('query_points', idx.point_masks)):
            arrays[name] = np.concatenate(rows).astype(np.int32) if rows else np.empty(0, np.int32)
            arrays[name+'_offsets'] = np.r_[0, np.cumsum([len(row) for row in rows])]
        save_npz(audit_path, True, **arrays)
        del arrays, trace
    banks = idx.banks
    ctx = prepare_point_context(scene, cache, evidence, joint, prepared=prepared,
                                geometry=(xyz, idx.graph), pixel_stats=banks[2:])
    pool_banks = (banks[0], banks[1], banks[3])
    if compact:
        if scheduled is None:
            del idx.banks
        pool_banks = None  # This recipe only uses the aggregated point bank.
        del banks, prepared, regions
    if not confidence_only:
        _, field, archive, _, _ = point_variants(ctx, joint, chunk, keep_base=False, fill_grey=False)
        if keep_point_values:
            archive['A_point_ids'] = np.flatnonzero(ctx['all_a'])
            archive['A_point_field'] = field[archive['A_point_ids']].cpu()
    source = point_sources(ctx, joint)
    if source_probe is not None:
        archive['source_probe'] = source_probe(ctx, source)
    if compact:
        del ctx['mapped']
    pools, pool_native, *_ = prototype_inputs(
        ctx, pool_banks, source, None, chunk, joint, {INTERSECTION_POOL, *comparison_pools}, core,
        region_gain=region_gain)
    proto = pools[INTERSECTION_POOL]
    units = normalize(proto, dim=1)
    choice = choose_consensus(ctx['ids'], ctx['verts'], units if compact else units[ctx['aa']],
                              ctx['camera_seen'], ctx['kind'], ctx['agreement'], None,
                              feature_rows=ctx['aa'] if compact else None, batch=chunk)
    count = np.bincount(ctx['ids'], minlength=len(xyz))
    confidence = overlap_confidence(count, ctx['verts'], choice)
    if confidence_only:
        context = {key: ctx[key] for key in ('visible', 'frames', 'ids', 'aa', 'a_count')}
        return xyz, meta, context, confidence
    rows = np.flatnonzero(count[ctx['ids']] == 1)
    for start in range(0, len(rows), chunk):
        part = rows[start:start+chunk]
        field[ctx['ids'][part]] = proto[ctx['aa'][part]]
    overlap, vectors = overlap_vectors(ctx, proto, choice, source[2], count>1, False, chunk)
    field[overlap] = vectors
    direct = source[2] if completion_probe is not None else None
    if compact:
        source = None
        del vectors
        del ctx['pixel'], ctx['native'], ctx['source']
    geometry = 'geometry/train' if meta['split'] == 'train' else 'validation'
    with np.load(geometry_root/geometry/f'{scene}.npz', allow_pickle=False) as geom:
        normals = geom['normal']
        edges = geom['edges'] if 'edges' in geom.files else None
    if edges is None:
        graph = idx.graph.tocoo()
        keep = graph.row<graph.col
        edges = np.stack((graph.row[keep], graph.col[keep]), axis=1)
    _, owner, reliable = apply_gray_completion(ctx, normals, field, archive)
    if completion_probe is not None:
        parts = (ctx, field, direct, proto, count, choice, normals, edges, archive)
        if comparison_pools:
            parts += (pools, pool_native)
        archive['completion_probe'] = completion_probe(*parts)
    archive['pooled_A_confidence'] = confidence
    selected = idx, meta, ctx, field, proto, owner, reliable, normals, edges, source
    return (*selected, archive, choice) if return_evidence else selected


def run(scene, cache, joint, maps, min_points):
    idx, meta, ctx, field, _, owner, reliable, normals, edges, source = load_selected_semantics(
        scene, cache, joint)
    xyz, seen = idx.xyz, ctx['visible']
    outside = seen & ~ctx['all_a']
    has_odise = source[1] > 0
    candidates, residual, single, single_domain, diagnostics = residual_regions(idx, outside, min_points)

    surface = local_surface_graph(xyz, normalize(torch.as_tensor(normals), dim=1).numpy(), edges, owner)
    proposal = torch.zeros_like(field)
    valid = local_uncovered(surface, xyz, ctx['pixel'], normalize(field, dim=1), proposal, owner,
                            reliable, outside, ctx['camera_count'])
    neighbors, neighbor_ids = with_neighbors(field, proposal/LOCAL_FILL_SHARE, valid)
    updated = blend_regions(field, candidates)
    single_update = blend_regions(field, single)
    combined = blend_regions(field, candidates + single)
    combined[neighbor_ids] = neighbors[neighbor_ids]

    labels, _ = train_ground_truth(scene, V3/'geometry', maps)
    axes = dict(all=np.ones_like(seen), outside=outside, outside_odise=outside & has_odise,
                outside_no_odise=outside & ~has_odise, residual_points=residual, single_view_points=single_domain)
    counts = {name: score_labels(readout(joint, values), labels, axes)
              for name, values in (('reference', field), ('neighbors', neighbors), ('residual', updated),
                                   ('single_view', single_update),
                                   ('combined', combined))}
    instance, _ = native_truth(meta, xyz)
    scored, correct = region_purity(candidates, instance, idx.point_masks)
    single_scored, single_correct = region_purity(single, instance, idx.point_masks)
    stats = dict(outside=int(outside.sum()), direct_odise=int((outside&has_odise).sum()),
                 neighbors=len(neighbor_ids), residual=int(residual.sum()), weak_A=len(candidates),
                 residual_labeled_matched=scored, residual_same_instance=correct,
                 single_view_points=int(single_domain.sum()), single_view_A=len(single),
                 single_view_labeled_matched=single_scored, single_view_same_instance=single_correct,
                 **diagnostics)
    return dict(counts=counts, stats=stats)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--scenes-from', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--min-points', type=int, default=MIN_SHARED)
    args = p.parse_args()
    if args.min_points < 2:
        p.error('--min-points must be at least 2')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    scenes = json.loads(args.scenes_from.read_bytes())['scenes']
    report = dict(scenes=scenes, by_scene={}, overlap=RESIDUAL_OVERLAP, min_shared=args.min_points,
                  odise_cosine=ODISE_COSINE, residual_blend=RESIDUAL_BLEND,
                  semantics='same primary A; strictly visible outside A updated; old gray frozen')
    if args.out.is_file():
        report = json.loads(args.out.read_bytes())
        assert report['scenes'] == scenes
        assert report['min_shared'] == args.min_points
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    maps = label_maps()
    groups = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz', allow_pickle=False) as bank:
        groups['200'].update({g: bank[g] for g in ('head', 'common', 'tail')})
    for scene in scenes:
        if scene in report['by_scene']:
            continue
        report['by_scene'][scene] = run(scene, args.cache, joint, maps, args.min_points)
        report['metrics'] = report_metrics(report, groups)
        save_json(args.out, report)
        print(scene, report['by_scene'][scene]['stats'], flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
