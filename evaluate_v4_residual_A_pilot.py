"""Test local A evidence and weak masks on strictly visible points outside all first-pass A."""

import argparse
from pathlib import Path
import json

import numpy as np
from scipy.sparse.csgraph import connected_components
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_A_pool_and_overlap import report_metrics
from evaluate_v4_odise_point_and_surface import local_surface_graph
from evaluate_v4_outside_A_semantics import with_neighbors
from evaluate_v4_point_or_b import LOCAL_FILL_SHARE, local_uncovered
from evaluate_v4_selected_holdout import score_labels
from evaluate_v4_threshold_sweep import native_truth
from evaluate_v4_view_semantics import V3, VOCABS, readout
from sonata_full_data import save_json
from sonata_teacher_readout import label_maps, train_ground_truth
from v7_target_pipeline import load_selected_semantics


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
