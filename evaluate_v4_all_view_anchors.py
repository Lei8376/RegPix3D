"""Compare first-view and all-view V4 anchors on complete cached ScanNet scenes."""

from project_paths import V3_ROOT

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import runpy
import time

import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components
import torch
from torch.nn import functional as F

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_core_probe import MIN_OVERLAP, load_pixel_banks
from evaluate_v4_point_selection import (
    component_mask, evidence_for_points, mesh_graph, proposals, select_points, weak_local_seeds,
)
from evaluate_v4_threshold_sweep import feature_references, keys, load_scene, native_truth, projected_masks
from fuse import normalized
from sonata_full_data import DATASET, save_json
from sonata_teacher_readout import CONSTANTS

CORE_OVERLAP = .50
INSTANCE_MATCH_PURITY = .50
V3 = V3_ROOT


@dataclass
class Region:
    anchor: int
    confidence: str
    residual: bool
    core: np.ndarray
    pool: np.ndarray
    points: np.ndarray
    shape_points: np.ndarray
    lseg_scoreable: int = 0
    prediction: dict | None = None


def incidence(rows, vertices):
    offsets = np.r_[0, np.cumsum([len(row) for row in rows])]
    indices = np.concatenate(rows) if rows else np.empty(0, np.int32)
    return csr_matrix((np.ones(len(indices), np.int32), indices, offsets),
                      shape=(len(rows), vertices))


class SceneAnchors:
    def __init__(self, evidence, xyz, frames, *, indexed=False, indexed_proposals=False, bank_device='cuda',
                 prefetch_io=False, bank_file=None, core_min_overlap=MIN_OVERLAP,
                 core_overlap=CORE_OVERLAP):
        self.xyz = xyz
        self.frames = frames
        self.entries = keys(frames)
        self.entry_ids = {entry: i for i, entry in enumerate(self.entries)}
        self.point_masks = projected_masks(frames, self.entries)
        self.cameras = np.asarray([frames[i].camera for i, _ in self.entries])
        self.graph = mesh_graph(evidence, xyz)
        self.banks = load_pixel_banks(frames, len(xyz), evidence, bank_device=bank_device,
                                      prefetch_io=prefetch_io, bank_file=bank_file)
        membership = incidence(self.point_masks, len(xyz))
        self.membership = membership.T.tocsr() if indexed else membership
        self.indexed = indexed
        self.indexed_proposals = indexed_proposals
        self.core_min_overlap = core_min_overlap
        self.core_overlap = core_overlap
        if indexed_proposals:
            if not indexed:
                raise ValueError('Indexed proposals require vertex-to-mask incidence')
            self.entry_frames, self.entry_queries = np.asarray(self.entries, dtype=np.int32).reshape(-1, 2).T

    def seed_components(self, point_ids, confirmed):
        remainder = point_ids[~confirmed[point_ids]]
        if len(remainder) == len(point_ids):
            return [remainder] if len(remainder) else []
        if len(remainder) < MIN_OVERLAP:
            return []
        _, labels = connected_components(self.graph[remainder][:, remainder], directed=False)
        sizes = np.bincount(labels)
        groups = np.flatnonzero(sizes >= MIN_OVERLAP)
        return [remainder[labels == i] for i in sorted(groups, key=lambda i: (-sizes[i], i))]

    def intersection_counts(self, point_ids):
        if self.indexed:
            return np.bincount(self.membership[point_ids].indices, minlength=len(self.entries))
        return np.asarray(self.membership[:, point_ids].sum(axis=1)).ravel()

    def match(self, anchor, point_ids, confirmed, residual):
        source = self.frames[self.entries[anchor][0]]
        hits = self.intersection_counts(point_ids)
        fractions = np.zeros(len(hits), np.float32)
        visible = {}
        strong = []
        core = np.zeros_like(confirmed)
        seed = core.copy()
        seed[point_ids] = True
        for candidate in np.flatnonzero((hits >= self.core_min_overlap) & (self.cameras != source.camera)):
            j, _ = self.entries[candidate]
            other = self.point_masks[candidate]
            other_known = source.lookup[other] >= 0
            if residual:
                other_known &= ~confirmed[other]
            if j not in visible:
                visible[j] = np.count_nonzero(self.frames[j].lookup[point_ids] >= 0)
            smaller_fraction = hits[candidate] / max(visible[j], np.count_nonzero(other_known))
            fractions[candidate] = smaller_fraction
            if smaller_fraction >= self.core_overlap:
                strong.append(int(candidate))
                core[other[seed[other]]] = True
        return seed, hits, fractions, strong, core

    def proposal_matches(self, reference, hits, threshold, refs=None):
        candidates = np.flatnonzero(hits >= MIN_OVERLAP)
        frames, start = np.unique(self.entry_frames[candidates], return_index=True)
        for frame_id, group in zip(frames, np.split(candidates, start[1:])):
            frame = self.frames[frame_id]
            visible = np.count_nonzero(frame.lookup[reference] >= 0)
            group = group[hits[group] / max(1, visible) >= threshold]
            if refs is not None and len(group):
                others = [value for camera, value in refs.items() if camera != frame.camera]
                if others:
                    # Preserve the original full-frame matrix product. Only
                    # frames with a qualifying geometric candidate need it.
                    cosine = frame.embeddings @ normalized(np.mean(others, axis=0))
                    score = cosine[self.entry_queries[group]]
                    group = group[~np.isfinite(score) | (score >= .65)]
            yield group

    def indexed_pool(self, anchor, seed, core, strong, seed_hits):
        refs = feature_references(self.frames, self.entries, self.entries[anchor], strong)
        seed_ids = np.flatnonzero(seed)
        core_ids = np.flatnonzero(core)
        seed_pool = self.proposal_matches(seed_ids, seed_hits, .25)
        core_pool = self.proposal_matches(core_ids, self.intersection_counts(core_ids), .15, refs)
        return np.unique(np.concatenate(([anchor], strong, *seed_pool, *core_pool))).astype(np.int32)

    def point_selection(self, pool, core):
        positive, rival = evidence_for_points(
            self.frames, self.entries, self.point_masks, self.cameras, pool, core,
        )
        outputs, count = select_points(self.xyz, self.graph, self.banks, core, positive, rival)
        geometry = outputs['connected_or_confirmed']
        pixel = outputs['connected_or_confirmed_lseg']
        linked = component_mask(pixel, self.graph, core | (geometry & (positive >= 3) & (rival == 0)))
        return geometry, linked, count

    def strong_region(self, anchor, seed, core, strong, residual, seed_hits):
        if self.indexed_proposals:
            pool = self.indexed_pool(anchor, seed, core, strong, seed_hits)
        else:
            pool = proposals(self.frames, self.entries, self.entry_ids, self.entries[anchor],
                             seed, core, strong)
            pool = np.union1d(pool, strong).astype(np.int32)
        geometry, selected, count = self.point_selection(pool, core)
        return Region(anchor, 'strong', residual, np.flatnonzero(core), pool,
                      np.flatnonzero(selected), np.flatnonzero(geometry), count)

    def weak_region(self, anchor, seed, hits, fractions, residual):
        local, choices, _ = weak_local_seeds(self.frames, self.entries, self.point_masks,
                                             self.cameras, self.entries[anchor], seed, hits, fractions)
        for method in ('reanchor', 'local_three', 'local_two'):
            core = local[method]
            if core.any():
                pool = np.union1d([anchor], choices).astype(np.int32)
                geometry, selected, count = self.point_selection(pool, core)
                return Region(anchor, method, residual, np.flatnonzero(core), pool,
                              np.flatnonzero(seed | selected), np.flatnonzero(seed | geometry), count)
        points = np.flatnonzero(seed)
        return Region(anchor, 'single_view', residual, np.empty(0, np.int32),
                      np.asarray([anchor]), points, points)

    def schedule(self, first_only, *, trace=None, full_projection_match=False):
        eligible = [i for i, (f, _) in enumerate(self.entries)
                    if len(self.point_masks[i]) and (not first_only or f == 0)]
        confirmed = np.zeros(len(self.xyz), bool)
        used_in_core = set()
        strong_regions, weak_regions = [], []
        strong_trace, weak_trace = [], []
        inventory = Counter(nonempty_anchors=len(eligible))
        # Strong candidates get first access across the entire inventory. The
        # weak pass sees the final reliable coverage and never claims points.
        pass_index = 0
        while True:
            new_regions = 0
            for anchor in eligible:
                original = self.point_masks[anchor]
                full_match = None
                full_region = None
                for component in self.seed_components(original, confirmed):
                    # A prior component can claim this surface through another view.
                    remaining = component[~confirmed[component]]
                    residual = len(remaining) < len(original)
                    if residual and len(remaining) < MIN_OVERLAP:
                        continue
                    if full_projection_match:
                        if full_match is None:
                            full_match = self.match(anchor, original, confirmed, False)
                        seed, hits, _, members, core = full_match
                    else:
                        seed, hits, _, members, core = self.match(anchor, remaining, confirmed, residual)
                    if not members:
                        continue
                    if full_projection_match:
                        if full_region is None:
                            full_region = self.strong_region(anchor, seed, core, members, residual, hits)
                        region = full_region
                        if not np.isin(remaining, region.shape_points).any():
                            continue
                    else:
                        region = self.strong_region(anchor, seed, core, members, residual, hits)
                    strong_regions.append(region)
                    if trace is not None:
                        strong_trace.append((remaining, members))
                    used_in_core.update(members)
                    used_in_core.add(anchor)
                    # Weak masks and LSeg additions do not close new anchors.
                    confirmed[region.shape_points] = True
                    new_regions += 1
                    if full_projection_match:
                        break
            if pass_index:
                inventory['late_strong'] += new_regions
            pass_index += 1
            # Full masks and their matches are invariant. Later passes can
            # only remove residual points, so they cannot unlock full matches.
            if full_projection_match or not new_regions:
                break
        inventory['strong_passes'] = pass_index
        inventory['strong_member_without_new_seed'] = sum(
            anchor in used_in_core and not self.seed_components(self.point_masks[anchor], confirmed)
            for anchor in eligible
        )
        for anchor in eligible:
            original = self.point_masks[anchor]
            for component in self.seed_components(original, confirmed):
                residual = len(component) < len(original)
                seed, hits, fractions, strong, _ = self.match(anchor, component, confirmed, residual)
                if not full_projection_match:
                    assert not strong, 'Strong sweep must converge before fallbacks'
                weak_regions.append(self.weak_region(anchor, seed, hits, fractions, residual))
                if trace is not None:
                    weak_trace.append((component, []))
        inventory['queries_participating_in_strong_cores'] = len(used_in_core)
        if trace is not None:
            trace.extend(strong_trace + weak_trace)
        return strong_regions + weak_regions, dict(inventory)

    def readout(self, scene, regions, visual_dir, joint):
        # The capture retained original cache query order. Check that the
        # regional feature rows and the saved strict projection still agree.
        vectors = []
        offset = 0
        for frame in self.frames:
            with np.load(visual_dir / f'{scene}_{frame.name}.npz', allow_pickle=False) as z:
                clip = z['maskclip'].astype(np.float32)
            path = DATASET.parent / 'odise_features' / scene / f'{frame.name}_odise.npz'
            with np.load(path, allow_pickle=False) as z:
                native = normalized(z['mask_embeddings'].astype(np.float32))
            np.testing.assert_allclose(native, frame.embeddings, atol=1e-6)
            if clip.shape != (len(native), 768) or not np.isfinite(clip).all():
                raise ValueError(f'Invalid MaskCLIP alignment for {scene} frame {frame.name}')
            vectors.append(clip)
            offset += len(clip)
        assert offset == len(self.entries)
        clip = np.concatenate(vectors)
        native = np.concatenate([f.embeddings for f in self.frames])
        _, _, pixel_sum, _ = self.banks
        active = np.unique(np.concatenate([r.points for r in regions]))
        projected = torch.zeros((len(self.xyz), joint.queries['20'].shape[1]), device='cuda')
        for start in range(0, len(active), 8192):
            ids = torch.as_tensor(active[start:start+8192], device='cuda')
            projected[ids] = joint.pixel_only(F.normalize(pixel_sum[ids], dim=1))
        point_vectors, clip_vectors, native_vectors = [], [], []
        for region in regions:
            weights = np.asarray([np.intersect1d(region.points, self.point_masks[q], assume_unique=True).size
                                  for q in region.pool])
            localized = region.pool[weights > 0]
            weights = weights[weights > 0]
            if not len(localized):
                raise ValueError('No regional evidence for a nonempty A')
            groups = self.cameras[localized]
            for source, target in ((clip, clip_vectors), (native, native_vectors)):
                means = []
                for camera in np.unique(groups):
                    belongs = groups == camera
                    means.append(np.average(source[localized[belongs]], axis=0, weights=weights[belongs]))
                target.append(np.mean(means, axis=0))
            point_vectors.append(projected[region.points].mean(0))
        cx, nx = (F.normalize(torch.as_tensor(np.asarray(rows), device='cuda', dtype=torch.float32), dim=1)
                  for rows in (clip_vectors, native_vectors))
        zero = torch.zeros((len(regions), 512), dtype=torch.float32, device='cuda')
        _, reg20, reg200 = joint.terms(zero, cx, nx, torch.ones(len(regions), device='cuda'))
        yz = joint.classify(torch.stack(point_vectors) + (.5**1.55)*reg20 + 4.*reg200)
        for i, region in enumerate(regions):
            region.prediction = {n: int(p[i]) for n, p in yz.items()}


def ratio(n, d):
    return float(n / d) if d else None


def coverage(regions, seen):
    membership = incidence([r.points for r in regions], len(seen))
    counts = np.asarray(membership.sum(axis=0)).ravel()
    assert not np.any((counts > 0) & ~seen)
    support = np.asarray(membership.sum(axis=1)).ravel()
    pairs = triu(membership @ membership.T, k=1, format='coo')
    iou = pairs.data / (support[pairs.row] + support[pairs.col] - pairs.data)
    pair_rows = [dict(a=int(a), b=int(b), shared_points=int(hit), iou=float(score))
                 for a, b, hit, score in zip(pairs.row, pairs.col, pairs.data, iou)]
    known, overlapping = counts > 0, counts >= 2
    strong = np.asarray([r.confidence == 'strong' for r in regions], dtype=bool)
    strong_counts = np.asarray(membership[strong].sum(axis=0)).ravel()
    weak_counts = counts - strong_counts
    reliable = strong_counts > 0
    pair_types = np.count_nonzero(np.stack([strong[pairs.row], strong[pairs.col]]), axis=0)
    result = dict(vertices=len(seen), visible=int(seen.sum()), regions=len(regions),
                  by_confidence=dict(Counter(r.confidence for r in regions)),
                  residual_regions=sum(r.residual for r in regions),
                  covered=int(known.sum()), covered_fraction=float(known.mean()),
                  covered_visible_fraction=ratio(known.sum(), seen.sum()),
                  strong_only_points=int(reliable.sum()), strong_only_fraction=float(reliable.mean()),
                  weak_exclusive_points=int((known & ~reliable).sum()),
                  unassigned=int((~known).sum()), unassigned_visible=int((~known & seen).sum()),
                  never_visible=int((~seen).sum()), overlap_points=int(overlapping.sum()),
                  overlap_of_scene=float(overlapping.mean()), overlap_of_covered=ratio(overlapping.sum(), known.sum()),
                  candidate_pairs=len(regions)*(len(regions)-1)//2, overlapping_pairs=len(pair_rows),
                  overlap_iou_over_half=int((iou >= .50).sum()),
                  pairs_identical=int((iou == 1.).sum()),
                  overlap_breakdown={
                      name: dict(points=int(points.sum()), pairs=int((pair_types == code).sum()),
                                 pairs_iou_over_half=int(((pair_types == code) & (iou >= .50)).sum()))
                      for code, name, points in (
                          (0, 'weak_weak', weak_counts >= 2),
                          (1, 'strong_weak', (strong_counts > 0) & (weak_counts > 0)),
                          (2, 'strong_strong', strong_counts >= 2),
                      )},
                  max_pair_shared=int(pairs.data.max(initial=0)), max_pair_iou=float(iou.max(initial=0.)),
                  max_point_multiplicity=int(counts.max(initial=0)))
    return result, pair_rows


def evaluate(regions, scene, meta, xyz, seen, classes):
    gt, names = native_truth(meta, xyz)
    with np.load(V3 / 'validation' / f'{scene}.npz', allow_pickle=False) as z:
        truth = {n: z[f'truth{n}'] for n in classes}
    metrics, object_rows = [], []
    matched = defaultdict(list)
    for i, r in enumerate(regions):
        ids = r.points
        known = gt[ids] >= 0
        match = np.bincount(gt[ids][known])
        instance = int(match.argmax()) if len(match) else None
        hits = int(match[instance]) if instance is not None else 0
        purity = ratio(hits, int(known.sum()))
        # A fragment belongs to at most one GT object. Most of the annotated
        # area must come from that object. Small fragments are retained.
        eligible = bool(purity is not None and purity >= INSTANCE_MATCH_PURITY)
        if eligible:
            matched[instance].append(i)
        row = dict(a=i, confidence=r.confidence, residual=r.residual, points=len(ids),
                   core_points=len(r.core), candidate_masks=len(r.pool), lseg_scoreable=r.lseg_scoreable,
                   lseg_added=int(np.setdiff1d(ids, r.shape_points, assume_unique=True).size),
                   lseg_removed=int(np.setdiff1d(r.shape_points, ids, assume_unique=True).size),
                   instance_id=instance, instance_label=names.get(instance), match_eligible=eligible,
                   instance_true_points=hits, instance_annotated_points=int(known.sum()),
                   instance_purity=purity)
        for n, labels in classes.items():
            pred = r.prediction[n]
            actual = truth[n][ids]
            valid = actual >= 0
            positive = int((actual == pred).sum())
            distribution = np.bincount(actual[valid])
            dominant = int(distribution.argmax()) if len(distribution) else None
            row.update({f'pred{n}': labels[pred], f'dominant{n}': labels[dominant] if dominant is not None else None,
                        f'points_labeled{n}': int(valid.sum()), f'points_correct{n}': positive,
                        f'purity{n}': ratio(positive, valid.sum()),
                        f'majority_correct{n}': pred == dominant if dominant is not None else None})
        metrics.append(row)
    for instance, name in names.items():
        target = gt == instance
        whole = int(target.sum())
        detectable = int((target & seen).sum())
        expected = truth['20'][target]
        histogram = np.bincount(expected[expected >= 0])
        name20 = classes['20'][histogram.argmax()] if len(histogram) else None
        assigned = matched[instance]
        correct = [i for i in assigned if metrics[i]['pred20'] == name20]
        article = dict(instance_id=instance, raw_class=name, class20=name20,
                       points=whole, visible=detectable, visible_fraction=ratio(detectable, whole))
        for tag, group in (('', assigned), ('class_correct_', correct)):
            found = [regions[i].points[target[regions[i].points]] for i in group]
            counts = [len(p) for p in found]
            best_at = int(np.argmax(counts)) if counts else None
            best = counts[best_at] if counts else 0
            union = len(np.unique(np.concatenate(found))) if found else 0
            union_size = len(np.unique(np.concatenate([regions[i].points for i in group]))) if group else 0
            article.update({tag+'fragment_count': len(group), tag+'regions': group,
                            tag+'best_a': group[best_at] if group else None,
                            tag+'best_points': best, tag+'union_points': union,
                            tag+'best_recall': ratio(best, whole), tag+'union_recall': ratio(union, whole),
                            tag+'best_visible_recall': ratio(best, detectable),
                            tag+'union_visible_recall': ratio(union, detectable),
                            tag+'union_iou': ratio(union, whole + union_size - union)})
        object_rows.append(article)
    return metrics, object_rows


def semantic_summary(rows, n, label=None):
    evaluated = [r for r in rows if r[f'points_labeled{n}'] and (label is None or r[f'pred{n}'] == label)]
    points = sum(r[f'points_labeled{n}'] for r in evaluated)
    correct = sum(r[f'points_correct{n}'] for r in evaluated)
    return dict(evaluable_regions=len(evaluated), majority_correct=sum(r[f'majority_correct{n}'] for r in evaluated),
                majority_accuracy=ratio(sum(r[f'majority_correct{n}'] for r in evaluated), len(evaluated)),
                labeled_point_memberships=points, correctly_labeled_memberships=correct,
                point_precision=ratio(correct, points))


def pixel_shape_diagnostic(regions, labels):
    totals = Counter()
    ious = defaultdict(list)
    for region in regions:
        if region.confidence != 'strong':
            continue
        reference = labels[region.shape_points]
        counts = np.bincount(reference[reference >= 0])
        if not len(counts) or counts.max() < INSTANCE_MATCH_PURITY * counts.sum():
            continue
        # Freeze the instance match from the geometry arm so LSeg cannot
        # improve its score by switching to another ground-truth target.
        target = counts.argmax()
        target_size = int((labels == target).sum())
        after = labels[region.points]
        before_tp, after_tp = int(counts[target]), int((after == target).sum())
        before_fp, after_fp = int(counts.sum()) - before_tp, int((after >= 0).sum()) - after_tp
        ious['geometry'].append(before_tp / (target_size + before_fp))
        ious['geometry_lseg'].append(after_tp / (target_size + after_fp))
        added = labels[np.setdiff1d(region.points, region.shape_points, assume_unique=True)]
        removed = labels[np.setdiff1d(region.shape_points, region.points, assume_unique=True)]
        totals.update(changed_regions=int(bool(len(added) or len(removed))),
                      true_added=int((added == target).sum()),
                      other_added=int(((added >= 0) & (added != target)).sum()),
                      true_removed=int((removed == target).sum()),
                      other_removed=int(((removed >= 0) & (removed != target)).sum()))
    count = len(ious['geometry'])
    return dict(**totals, matched_regions=count,
                iou={arm: float(np.mean(rows)) for arm, rows in ious.items() if rows})


def csv_table(path, rows):
    if rows:
        with path.open('w', newline='') as out:
            table = csv.DictWriter(out, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)


def region_arrays(regions, index, readout, seen):
    arrays = {'visible': seen,
              'anchor_frame': np.asarray([index.frames[index.entries[r.anchor][0]].name for r in regions]),
              'anchor_query': np.asarray([index.entries[r.anchor][1] for r in regions], np.int32),
              'confidence': np.asarray([r.confidence for r in regions])}
    if readout:
        for n in ('20', '200'):
            arrays[f'pred{n}'] = np.asarray([r.prediction[n] for r in regions], np.int16)
    for name in ('core', 'pool', 'points', 'shape_points'):
        seq = [getattr(r, name) for r in regions]
        arrays[name] = np.concatenate(seq).astype(np.int32) if seq else np.empty(0, np.int32)
        arrays[name+'_offsets'] = np.r_[0, np.cumsum([len(x) for x in seq])]
    arrays['query_frame'] = np.asarray([index.frames[f].name for f, _ in index.entries])
    arrays['query_index'] = np.asarray([q for _, q in index.entries], np.int32)
    return arrays


def dump_regions(path, regions, index, rows, seen):
    arrays = region_arrays(regions, index, rows is not None, seen)
    np.savez_compressed(path, **arrays)
    if rows is None:
        return
    for row, frame, query in zip(rows, arrays['anchor_frame'], arrays['anchor_query']):
        row.update(anchor_frame=frame.item(), anchor_query=int(query))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('scenes', nargs='+')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    stage = Path(plan['evidence'])
    save_json(args.out/'settings.json', {
        'scenes': args.scenes, 'evidence': str(stage), 'frame_limit': None,
        'observation_limit': None, 'first_view': 'frame 0 in capture order',
        'core_bidirectional_overlap': CORE_OVERLAP, 'minimum_shared_vertices': MIN_OVERLAP,
        'instance_fragment_purity': INSTANCE_MATCH_PURITY,
        'semantic_readout': 'joint-projection.npz after A generation, mean projected LSeg per A '
                            'with camera-balanced ODISE native + MaskCLIP',
        'semantic_weights': {'odise_native': .35, 'maskclip': .65,
                             'regional_gain20': .5**1.55, 'regional_gain200': 4.},
    })
    names = runpy.run_path(str(CONSTANTS))
    classes = {n: names[f'CLASS_LABELS_{n}'] for n in ('20', '200')}
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    joint = JointCalibration.from_file(V3 / 'inputs' / 'joint-projection.npz')
    result = {}
    for scene in args.scenes:
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        evidence, metadata, xyz, frames, _, seen = load_scene(stage, scene, plan)
        index = SceneAnchors(evidence, xyz, frames)
        eligible = [len(p) for p in index.point_masks]
        raw_seen = np.asarray(index.membership.sum(axis=0)).ravel() > 0
        print(f'{scene}: {len(frames)} frames, {len(set(index.cameras))} camera groups, '
              f'{sum(bool(n) for n in eligible)} projected queries', flush=True)
        arms = {}
        for arm in ('first_view', 'all_views'):
            start = time.monotonic()
            regions, inventory = index.schedule(first_only=arm == 'first_view')
            coverage_data, pairs = coverage(regions, seen)
            arms[arm] = (regions, coverage_data, pairs, inventory, time.monotonic()-start)
            print(f'{scene} {arm}: {len(regions)} A, covered {coverage_data["covered"]} '
                  f'in {arms[arm][-1]:.1f}s', flush=True)
        # Both schedules are fixed before opening word-bank readout or GT.
        index.readout(scene, [r for group in arms.values() for r in group[0]], args.out / 'maskclip', joint)
        result[scene] = {
            'frames': len(frames), 'camera_groups': len(set(index.cameras)), 'first_frame': frames[0].name,
            'mask_queries': len(index.entries), 'projected_queries': sum(bool(n) for n in eligible),
            'points_in_any_odise_observation': int(raw_seen.sum()),
            'visible_without_any_odise_observation': int((seen & ~raw_seen).sum()),
        }
        instance_labels, _ = native_truth(metadata, xyz)
        for arm, (regions, shape, pairs, inventory, elapsed) in arms.items():
            rows, objects = evaluate(regions, scene, metadata, xyz, seen, classes)
            location = args.out / scene / arm
            location.mkdir(parents=True, exist_ok=True)
            dump_regions(location/'predictions.npz', regions, index, rows, seen)
            csv_table(location/'regions.csv', rows)
            csv_table(location/'instance-coverage.csv', objects)
            csv_table(location/'overlap-pairs.csv', pairs)
            eligible_rows = [r for r in rows if r['instance_purity'] is not None]
            summaries = {n: semantic_summary(rows, n) for n in classes}
            chairs = semantic_summary(rows, '20', label='chair')
            result[scene][arm] = dict(**shape, **inventory, seconds=elapsed,
                                     semantic=summaries, predicted_chair=chairs,
                                     strong_semantic20=semantic_summary(
                                         [r for r in rows if r['confidence'] == 'strong'], '20'),
                                     pixel_shape_diagnostic=pixel_shape_diagnostic(regions, instance_labels),
                                     instance_purity=ratio(sum(r['instance_true_points'] for r in eligible_rows),
                                                           sum(r['instance_annotated_points'] for r in eligible_rows)),
                                     chair_instances=[r for r in objects if r['class20'] == 'chair'])
        result[scene].update(total_seconds=time.monotonic()-started,
                             peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
        save_json(args.out/'summary.json', result)
        del index, arms, regions
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
