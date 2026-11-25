"""RegPix3D pipeline helpers from evaluate v4 all view anchors."""

from collections import Counter

from dataclasses import dataclass

import numpy as np

from scipy.sparse import csr_matrix

from scipy.sparse.csgraph import connected_components

import torch

from torch.nn import functional as F

from evaluate_v4_core_probe import MIN_OVERLAP, load_pixel_banks

from evaluate_v4_point_selection import component_mask, evidence_for_points, mesh_graph, proposals, select_points, weak_local_seeds

from evaluate_v4_threshold_sweep import feature_references, keys, projected_masks

from fuse import normalized

from sonata_full_data import DATASET

CORE_OVERLAP = .50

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
                 prefetch_io=False):
        self.xyz = xyz
        self.frames = frames
        self.entries = keys(frames)
        self.entry_ids = {entry: i for i, entry in enumerate(self.entries)}
        self.point_masks = projected_masks(frames, self.entries)
        self.cameras = np.asarray([frames[i].camera for i, _ in self.entries])
        self.graph = mesh_graph(evidence, xyz)
        self.banks = load_pixel_banks(frames, len(xyz), evidence, bank_device=bank_device,
                                      prefetch_io=prefetch_io)
        membership = incidence(self.point_masks, len(xyz))
        self.membership = membership.T.tocsr() if indexed else membership
        self.indexed = indexed
        self.indexed_proposals = indexed_proposals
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
        for candidate in np.flatnonzero((hits >= MIN_OVERLAP) & (self.cameras != source.camera)):
            j, _ = self.entries[candidate]
            other = self.point_masks[candidate]
            other_known = source.lookup[other] >= 0
            if residual:
                other_known &= ~confirmed[other]
            if j not in visible:
                visible[j] = np.count_nonzero(self.frames[j].lookup[point_ids] >= 0)
            smaller_fraction = hits[candidate] / max(visible[j], np.count_nonzero(other_known))
            fractions[candidate] = smaller_fraction
            if smaller_fraction >= CORE_OVERLAP:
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

    def schedule(self, first_only):
        eligible = [i for i, (f, _) in enumerate(self.entries)
                    if len(self.point_masks[i]) and (not first_only or f == 0)]
        confirmed = np.zeros(len(self.xyz), bool)
        used_in_core = set()
        strong_regions, weak_regions = [], []
        inventory = Counter(nonempty_anchors=len(eligible))
        # Strong candidates get first access across the entire inventory. The
        # weak pass sees the final reliable coverage and never claims points.
        pass_index = 0
        while True:
            new_regions = 0
            for anchor in eligible:
                original = self.point_masks[anchor]
                for component in self.seed_components(original, confirmed):
                    # A prior component can claim this surface through another view.
                    remaining = component[~confirmed[component]]
                    residual = len(remaining) < len(original)
                    if residual and len(remaining) < MIN_OVERLAP:
                        continue
                    seed, hits, _, members, core = self.match(anchor, remaining, confirmed, residual)
                    if not members:
                        continue
                    region = self.strong_region(anchor, seed, core, members, residual, hits)
                    strong_regions.append(region)
                    used_in_core.update(members)
                    used_in_core.add(anchor)
                    # Weak masks and LSeg additions do not close new anchors.
                    confirmed[region.shape_points] = True
                    new_regions += 1
            if pass_index:
                inventory['late_strong'] += new_regions
            pass_index += 1
            if not new_regions:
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
                assert not strong, 'Strong sweep must converge before fallbacks'
                weak_regions.append(self.weak_region(anchor, seed, hits, fractions, residual))
        inventory['queries_participating_in_strong_cores'] = len(used_in_core)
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
