"""Generate paired ScanNet masks from fixed, unlabeled mesh and teacher evidence."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.special import expit
from project import ROOT, SCANNET


def normalized(values):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(length, 1e-8)


def interpolate_features(path, uv, image_size):
    grid = np.load(path, mmap_mode='r', allow_pickle=False)
    height, width, channels = grid.shape
    xy = np.clip((uv + .5) * (np.array([width, height]) / image_size) - .5,
                 0, [width - 1, height - 1])
    features = np.empty((len(uv), channels), np.float32)
    for start in range(0, len(uv), 2048):
        points = xy[start:start + 2048]
        left, top = points.astype(np.int32).T
        right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
        wx, wy = (points - np.column_stack((left, top))).astype(np.float32).T
        features[start:start + len(points)] = normalized(
            grid[top, left] * ((1 - wx) * (1 - wy))[:, None]
            + grid[top, right] * (wx * (1 - wy))[:, None]
            + grid[bottom, left] * ((1 - wx) * wy)[:, None]
            + grid[bottom, right] * (wx * wy)[:, None])
    if features.shape[1] != 512 or not np.isfinite(features).all():
        raise ValueError(f'Unexpected LSeg features in {path}')
    return features


@dataclass
class View:
    name: str
    ids: np.ndarray
    lookup: np.ndarray
    scores: np.ndarray
    masks: np.ndarray
    embeddings: np.ndarray
    query_ids: np.ndarray
    features: np.ndarray

    @classmethod
    def load(cls, scene, frame, num_vertices, projections, lseg, raw):
        with np.load(projections / f'{scene}_{frame}_projection.npz', allow_pickle=False) as data:
            ids, uv = data['vertex_id'], data['uv']
        lookup = np.full(num_vertices, -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)
        if len(ids) and (np.any(np.diff(ids) <= 0) or ids.min() < 0 or ids.max() >= num_vertices):
            raise ValueError(f'Invalid projection indices in {scene}/{frame}')
        u, v = np.rint(uv).astype(np.int32).T
        image = SCANNET / 'scannet_2d' / scene / 'color' / f'{frame}.jpg'
        with Image.open(image) as rgb:
            image_size = np.array(rgb.size)
        path = (raw / f'{scene}_{frame}_queries.npz' if raw else
                ROOT / 'odise_features' / scene / f'{frame}_odise.npz')
        with np.load(path, allow_pickle=False) as data:
            embeddings = data['mask_embeddings'].astype(np.float32)
            if raw:
                raster = data['mask_logits']
                scores = expit(raster[:, v, u].astype(np.float32)).astype(np.float16)
                query_ids = data['query_ids']
            else:
                raster = data['masks']
                scores = raster[:, v, u]
                query_ids = np.arange(int(data['num_masks']))
            if raster.shape[1:] != tuple(image_size[::-1]) or len(raster) != len(embeddings):
                raise ValueError(f'Masks and embeddings disagree in {path}')
        if (len(query_ids) != len(scores) or len(np.unique(query_ids)) != len(scores)
                or not np.isfinite(scores).all() or not np.isfinite(embeddings).all()):
            raise ValueError(f'Invalid teacher outputs in {path}')
        features = interpolate_features(lseg / f'{scene}_{frame}_lseg.npy', uv, image_size)
        return cls(frame, ids, lookup, scores, scores >= .5, normalized(embeddings), query_ids, features)


def largest_component(graph, ids):
    _, labels = connected_components(graph[ids][:, ids], directed=False)
    return ids[labels == np.bincount(labels).argmax()]


def match_views(anchor_index, query, anchor_support, roi, views, cfg):
    anchor = views[anchor_index]
    anchor_points = np.isin(roi, anchor_support, assume_unique=True)
    visible_at_anchor = anchor.lookup[roi] >= 0
    matches = [(anchor_index, query, 1., len(anchor_support), len(anchor_support))]
    for index, view in enumerate(views):
        if index == anchor_index:
            continue
        rows = view.lookup[roi]
        common = visible_at_anchor & (rows >= 0)
        reference = anchor_points[common]
        if reference.sum() < cfg['min_shared_support']:
            continue
        masks = view.masks[:, rows[common]]
        intersections = masks[:, reference].sum(axis=1)
        unions = masks.sum(axis=1) + reference.sum() - intersections
        iou = intersections / np.maximum(unions, 1)
        iou[intersections < cfg['min_shared_support']] = -1
        if len(iou) and iou.max() >= cfg['association_iou']:
            best = int(iou.argmax())
            matches.append((index, best, float(iou[best]), int(common.sum()), int(intersections[best])))
    return matches


def pixel_scores(roi, core, outer, band, matches, views, cfg):
    """For each scored view pool normalized core and outer samples from the other views."""
    score = np.zeros(len(roi), np.float32)
    counts = np.zeros(len(roi), np.int16)
    status = {'attempts': 0, 'skipped_insufficient': 0, 'skipped_concentration': 0}
    inside_sum, outside_sum, inside_n, outside_n = [], [], [], []
    for index, *_ in matches:
        view = views[index]
        for region, sums, ns in ((core, inside_sum, inside_n), (outer, outside_sum, outside_n)):
            rows = view.lookup[roi[region]]
            rows = rows[rows >= 0]
            sums.append(view.features[rows].sum(axis=0))
            ns.append(len(rows))
    total_in, total_out = np.sum(inside_sum, axis=0), np.sum(outside_sum, axis=0)
    for slot, (index, *_) in enumerate(matches):
        view = views[index]
        scored = band & (view.lookup[roi] >= 0)
        if not scored.any():
            continue
        status['attempts'] += 1
        n_in, n_out = sum(inside_n) - inside_n[slot], sum(outside_n) - outside_n[slot]
        if min(n_in, n_out) < cfg['prototype_min']:
            status['skipped_insufficient'] += 1
            continue
        mu_in = (total_in - inside_sum[slot]) / n_in
        mu_out = (total_out - outside_sum[slot]) / n_out
        if min(np.linalg.norm(mu_in), np.linalg.norm(mu_out)) < cfg['prototype_concentration']:
            status['skipped_concentration'] += 1
            continue
        direction = (normalized(mu_in) - normalized(mu_out)) / 2
        score[scored] += view.features[view.lookup[roi[scored]]] @ direction
        counts[scored] += 1
    return score / np.maximum(counts, 1), counts, status


def connected_prediction(graph, core, known, soft, cutoff):
    possible = np.flatnonzero(known & (soft >= cutoff))
    selected = np.zeros(len(soft), dtype=bool)
    if len(possible):
        _, labels = connected_components(graph[possible][:, possible], directed=False)
        selected[possible] = np.isin(labels, labels[core[possible]])
    return selected


def weighted_votes(votes, observed, weights):
    weights = np.asarray(weights, np.float32)[:, None]
    return (votes * weights).sum(axis=0) / np.maximum((observed * weights).sum(axis=0), 1e-8)


def fuse_scene(scene, payload, args, cfg, rng):
    with np.load(args.geometry / f'{scene}.npz', allow_pickle=False) as data:
        xyz, faces = data['xyz'], data['faces']
    if payload['vertices'] != len(xyz):
        raise ValueError(f'Mesh and projection vertex counts differ in {scene}')
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 0, 2]].reshape(-1, 2), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    a, b = edges.T
    lengths = np.maximum(np.linalg.norm(xyz[a] - xyz[b], axis=1), 1e-6)
    graph = csr_matrix((np.tile(lengths, 2), (np.r_[a, b], np.r_[b, a])),
                       shape=(len(xyz), len(xyz)))
    views = [View.load(scene, row['frame'], len(xyz), args.projections, args.lseg, args.raw)
             for row in payload['frames']]
    visible = np.stack([view.lookup >= 0 for view in views]).sum(axis=0, dtype=np.uint8)
    np.savez_compressed(args.out / f'{scene}_geometry.npz', xyz=xyz, edges=edges, visibility=visible)
    scrambled = [rng.permutation(len(view.embeddings)) for view in views]
    rows = []
    output = args.out / scene
    output.mkdir()
    for index, view in enumerate(views):
        for query, mask in enumerate(view.masks):
            anchor_ids = view.ids[mask]
            if len(anchor_ids) < cfg['anchor_vertices']:
                continue
            seed = largest_component(graph, anchor_ids)
            if len(seed) < cfg['anchor_vertices']:
                continue
            distance = dijkstra(graph, directed=True, indices=seed, min_only=True,
                                limit=cfg['roi_radius_m'])
            roi = np.flatnonzero(np.isfinite(distance))
            matches = match_views(index, query, seed, roi, views, cfg)
            lookup = np.stack([views[i].lookup[roi] for i, *_ in matches])
            observed = lookup >= 0
            support = observed.sum(axis=0)
            known = support > 0
            votes = np.zeros_like(observed, dtype=np.float32)
            for slot, (i, j, *_) in enumerate(matches):
                votes[slot, observed[slot]] = views[i].scores[j, lookup[slot, observed[slot]]]
            equal = weighted_votes(votes, observed, np.ones(len(matches)))
            core = ((equal >= cfg['core_threshold']) & (support >= cfg['core_views'])
                    & np.isin(roi, seed, assume_unique=True))
            outer = known & (equal <= cfg['outer_threshold'])
            band = known & (equal > cfg['outer_threshold']) & (equal < cfg['core_threshold'])
            pixel, pixel_count, status = pixel_scores(roi, core, outer, band, matches, views, cfg)
            weights = []
            shuffled_weights = []
            associations = []
            for i, j, iou, jointly_visible, overlap in matches:
                similarity = np.clip(view.embeddings[query] @ views[i].embeddings[j], -1, 1)
                shuffled_similarity = np.clip(view.embeddings[scrambled[index][query]]
                                              @ views[i].embeddings[scrambled[i][j]], -1, 1)
                weight = 1. if i == index else .25 + .375 * (1 + float(similarity))
                shuffled_weight = 1. if i == index else .25 + .375 * (1 + float(shuffled_similarity))
                weights.append(weight)
                shuffled_weights.append(shuffled_weight)
                associations.append(dict(frame=views[i].name, query_id=int(views[i].query_ids[j]),
                                         iou=iou, jointly_visible=jointly_visible, overlap=overlap,
                                         cosine=float(similarity), weight=weight, shuffled_weight=shuffled_weight))
            weighted = weighted_votes(votes, observed, weights)
            shuffled = weighted_votes(votes, observed, shuffled_weights)
            weight_array = np.asarray(weights)[:, None]
            high = np.max(np.where(observed, weight_array, -np.inf), axis=0)
            low = np.min(np.where(observed, weight_array, np.inf), axis=0)
            change_weight = known & ((high - low) > 1e-6)
            pixel_delta = cfg['lambda'] * pixel
            scores = dict(A=equal, B=equal + pixel_delta, C=weighted, D=weighted + pixel_delta,
                          C_shuffled=shuffled, D_shuffled=shuffled + pixel_delta)
            local_graph = graph[roi][:, roi]
            predictions = {}
            for group, soft in scores.items():
                scores[group] = np.clip(soft, 0, 1)
                predictions[f'hard_{group}'] = connected_prediction(
                    local_graph, core, known, scores[group], cfg['hard_threshold'])
            if np.any(core & ~known) or any(np.any(hard & ~known) for hard in predictions.values()):
                raise ValueError('A mask or core contains an unobserved vertex')
            candidate = f'{view.name}_{int(view.query_ids[query])}'
            np.savez_compressed(output / f'{candidate}.npz', roi=roi, anchor=seed, known=known,
                                observation_count=support, core=core, outer=outer, band=band,
                                pixel_count=pixel_count, pixel_delta=pixel_delta,
                                effective_weight=change_weight,
                                **{f'soft_{k}': v.astype(np.float32) for k, v in scores.items()},
                                **predictions)
            rows.append(dict(candidate=candidate, anchor_frame=view.name, anchor_query=int(view.query_ids[query]),
                             anchor_vertices=len(seed), roi_vertices=len(roi), known=int(known.sum()),
                             core=int(core.sum()), outer=int(outer.sum()), band=int(band.sum()),
                             pixel_scored=int((pixel_count > 0).sum()), multi_view=int((support >= 2).sum()),
                             different_weights=int(change_weight.sum()),
                             altered_soft_vote=int((np.abs(weighted - equal) > 1e-6).sum()),
                             associations=associations, **status))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projections', type=Path, required=True)
    parser.add_argument('--lseg', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.projections / 'summary.json').read_text())
    cfg = json.loads(args.config.read_text())
    args.out.mkdir()
    start = time.monotonic()
    rng = np.random.default_rng(cfg['shuffle_seed'])
    mode = 'pre-classification ODISE queries' if args.raw else 'cached postprocessed ODISE regions'
    manifest = dict(mode=mode, config=cfg, scenes={})
    for scene, payload in summary['scenes'].items():
        scene_start = time.monotonic()
        rows = fuse_scene(scene, payload, args, cfg, rng)
        manifest['scenes'][scene] = dict(candidates=rows, seconds=time.monotonic() - scene_start,
                                         frames=[row['frame'] for row in payload['frames']])
        print(f'{scene} {len(rows)} candidates', flush=True)
    manifest['seconds'] = time.monotonic() - start
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
