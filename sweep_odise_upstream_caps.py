"""Sweep upstream ODISE query caps through the frozen V1 mask-generation stages."""

import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
import torch

from audit_inputs import region_metadata
from audit_odise_candidate_recall import projected_anchors
from evaluate import labels_for_scene
from evaluate_refined_masks import fixed_pairs, fixed_scores, rates
from evaluate_unique_instances import boundaries, unique_mask_quality
from fuse import View, normalized
from instance_expand_graph import merge_view_unions, new_pairs, viewpoint_clusters
from instance_view_fusion import CONFIG, Observation, calibrate, merge_components
from instance_view_fusion import pair_geometry, sample_ids, view_histograms
from local_edge_cut import owners
from project import ROOT
from refine_full_view_masks import Frame, pixel_features, refine_ownership

OVERLAP_THRESHOLD = .8
MIN_VERTICES = 40


def graph_for(xyz, edges):
    u, v = edges.T
    return csr_matrix((np.ones(2 * len(u), bool), (np.r_[u, v], np.r_[v, u])),
                      shape=(len(xyz), len(xyz)))


def panoptic(logits, emb, scores, labels, chosen, names, stuff):
    if not len(chosen):
        return np.empty((0, *logits.shape[1:]), bool), emb[:0], [], []
    probabilities = expit(logits[chosen])
    winners = (probabilities * scores[chosen, None, None]).argmax(axis=0)
    mask_rows, embedding_rows, category_rows, query_rows = [], [], [], []
    merged = {}
    for slot, query in enumerate(chosen):
        positive = probabilities[slot] >= .5
        assigned = winners == slot
        if not positive.any() or assigned.sum() < OVERLAP_THRESHOLD * positive.sum():
            continue
        mask = assigned & positive
        if not mask.any():
            continue
        name = names[labels[query]]
        if name in merged:
            mask_rows[merged[name]] |= mask
            continue
        if name in stuff:
            merged[name] = len(mask_rows)
        mask_rows.append(mask)
        embedding_rows.append(emb[query])
        category_rows.append(name)
        query_rows.append(int(query))
    return (np.asarray(mask_rows, dtype=bool).reshape(-1, *logits.shape[1:]),
            np.asarray(embedding_rows, dtype=np.float32).reshape(-1, emb.shape[1]),
            category_rows, query_rows)


def cache_overlap(old, new, old_names, new_names):
    counts = dict(old_count=len(old), new_count=len(new), same_shape50=0,
                  same_shape_and_class50=0, old_best_iou_sum=0.)
    if len(old) and len(new):
        a, b = old.reshape(len(old), -1), new.reshape(len(new), -1)
        hits = a.astype(np.float32) @ b.T.astype(np.float32)
        iou = hits / np.maximum(a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :] - hits, 1)
        best = iou.argmax(axis=1)
        value = iou[np.arange(len(best)), best]
        hit = value >= .50
        counts.update(same_shape50=int(hit.sum()), same_shape_and_class50=int(
            (hit & (np.asarray(old_names) == np.asarray(new_names)[best])).sum()),
            old_best_iou_sum=float(value.sum()))
    return counts


def prepare_views(scene, item, xyz, args, variants, names, stuff):
    cameras = viewpoint_clusters(scene, [f['frame'] for f in item['frames']])
    views = {variant: [] for variant in variants}
    projects, frame_rows = [], []
    for row, camera in zip(item['frames'], cameras):
        name = row['frame']
        stem = f'{scene}_{name}'
        with np.load(Path(f"{item['batch']}-projection") / f'{stem}_projection.npz') as data:
            ids, uv = data['vertex_id'], data['uv']
        with np.load(ROOT / 'odise_features' / scene / f'{name}_odise.npz') as data:
            original, old_embeddings = data['masks'], data['mask_embeddings']
        old_names = [r['category_name'] for r in region_metadata(
            ROOT / 'odise_features' / scene / f'{name}_odise.npz')]
        with np.load(args.raw / 'raw' / f'{stem}_queries.npz') as data:
            logits = data['mask_logits'].astype(np.float32)
            emb = data['mask_embeddings'].astype(np.float32)
            query_ids = data['query_ids']
        with np.load(args.out / 'ranks' / f'{stem}.npz') as d:
            rank, scores, labels = d['rank'], d['scores'], d['labels']
            eligible = scores > 1 - d['objectness']
            if not np.array_equal(query_ids, d['query_ids']):
                raise ValueError(f'Query ordering mismatch for {stem}')
        if original.shape[1:] != logits.shape[1:]:
            raise ValueError(f'Raster mismatch for {stem}')
        lookup = np.full(len(xyz), -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)
        u, v = np.rint(uv).astype(np.int32).T
        projects.append((uv, original.shape[1:], int(camera)))
        frames = dict(scene=scene, frame=name, masks={}, background_pass={}, queries={})
        rendered = {}
        for k in variants:
            if k == 'cache':
                raster, embs, categories = original, old_embeddings, old_names
                queries = list(range(len(original)))
            else:
                picked = tuple(sorted(q for q in rank[:int(k)] if eligible[q]))
                frames['background_pass'][k] = len(picked)
                if picked not in rendered:
                    rendered[picked] = panoptic(logits, emb, scores, labels,
                                                np.asarray(picked, dtype=int), names, stuff)
                raster, embs, categories, queries = rendered[picked]
            if k == '40':
                frames['cache_reproduction'] = cache_overlap(original, raster, old_names, categories)
            masks = raster[:, v, u]
            frames['masks'][k] = len(masks)
            frames['queries'][k] = queries
            views[k].append(View(name, ids, lookup, masks, masks, normalized(embs.astype(np.float32)),
                                 np.asarray(queries), np.empty((0, 0), dtype=np.float32)))
        frame_rows.append(frames)
    return views, projects, frame_rows


def prepare_association(xyz, views, anchors, cameras, *, use_all_points=False):
    links_by_view = [owners(view) for view in views]
    nodes = []
    for i, per_view in enumerate(anchors):
        for j, points in enumerate(per_view):
            if len(points):
                coords = xyz[points]
                sample = points if use_all_points else sample_ids(points, 2048)
                nodes.append(Observation(f'{i}_{j}', i, j, points, sample,
                                         coords.min(axis=0), coords.max(axis=0)))
    hist, seen = view_histograms(nodes, views, links_by_view)
    legacy, _ = pair_geometry(nodes, views, hist, seen)
    extra, conflict = new_pairs(nodes, xyz, hist, seen, cameras, legacy, views, True, use_all_points=use_all_points)
    return nodes, legacy + extra, len(legacy), conflict, links_by_view


def associate(xyz, views, anchors, cameras, *, graph=None, use_semantics=True, use_all_points=False):
    if graph is None:
        graph = prepare_association(xyz, views, anchors, cameras, use_all_points=use_all_points)
    nodes, pairs, old, conflict, links_by_view = graph
    geometry = np.asarray([p['geometry'] for p in pairs])
    score = geometry
    if use_semantics:
        cosine = np.asarray([float(views[nodes[p['a']].view].embeddings[nodes[p['a']].query] @
                                  views[nodes[p['b']].view].embeddings[nodes[p['b']].query]) for p in pairs])
        _, calibration = calibrate(pairs[:old], cosine[:old], np.ones(old, bool), .70, .18)
        semantic = np.clip((cosine - calibration['center']) / calibration['scale'], -1, 1)
        score = geometry + CONFIG['semantic_weight'] * np.clip(1 - geometry, .2, .8) * semantic
    links = np.asarray([p['link'] for p in pairs], dtype=bool)
    groups, rejected = merge_components(len(nodes), links, score, pairs, conflict)
    masks = merge_view_unions(groups, nodes, views, links_by_view, len(xyz))
    return nodes, groups, masks, dict(nodes=len(nodes), groups=len(groups), links=int(links.sum()),
                                     rejected=rejected)


def refiner_frames(projects, views, nodes=(), groups=()):
    frames = []
    for view, (uv, shape, camera) in zip(views, projects):
        frames.append(Frame(view.name, view.ids, uv, shape, view.masks, view.embeddings,
                            np.full(len(view.masks) + 1, -1, np.int32), owners(view), view.lookup, camera))
    for group, members in enumerate(groups):
        for i in members:
            node = nodes[i]
            frames[node.view].query_group[node.query] = group
    return frames


def baseline(masks, vertices):
    owner = np.full(vertices, -1, np.int32)
    soft = np.zeros(vertices, np.float32)
    support = np.zeros(vertices, np.int16)
    uncertain = np.zeros(vertices, bool)
    for g, result in enumerate(masks):
        hard = result['hard']
        points = result['roi'][hard]
        if (owner[points] >= 0).any():
            raise ValueError('Overlapping instance assignments')
        owner[points], soft[points], support[points] = g, result['soft'][hard], result['views'][hard]
        uncertain[result['roi'][result['uncertain']]] = True
    return owner, soft, support, uncertain


def candidate_stats(anchors, views, truth):
    count, hits, iou_sum = 0, 0, 0.
    classes = {}
    for rows, view in zip(anchors, views):
        known = truth[view.ids]
        domain = known >= 0
        gt = np.bincount(known[domain])
        valid = np.flatnonzero(gt >= MIN_VERTICES)
        best = np.zeros(len(gt), dtype=np.float32)
        for points in rows:
            observed = truth[points]
            inter = np.bincount(observed[observed >= 0], minlength=len(gt))
            best = np.maximum(best, inter / np.maximum(gt + len(points) - inter, 1))
        count += len(valid)
        hits += int((best[valid] >= .50).sum())
        iou_sum += float(best[valid].sum())
        for q in valid:
            c = classes.setdefault(int(q), [0, 0, 0.])
            c[0] += 1
            c[1] += int(best[q] >= .5)
            c[2] += float(best[q])
    return dict(observations=count, covered50=hits, best_iou_sum=iou_sum, instances=classes)


def mask_stats(data, groups, xyz, edge, gt_boundary, truth, annotated, visible):
    fixed = fixed_pairs(data['original'], truth, annotated, groups)
    stats = {}
    for arm in ('original', 'odise', 'lseg', 'dual'):
        labels = data[arm]
        mask_points = [np.flatnonzero(labels == g) for g in range(groups)]
        state, matched = unique_mask_quality(np.full(len(xyz), -1, np.int32), mask_points,
            annotated, truth, edge, gt_boundary, xyz, .05, MIN_VERTICES)
        fixed_state = fixed_scores(labels, truth, annotated, fixed, edge, gt_boundary, xyz)
        state.update(assigned=int(((labels >= 0) & visible).sum()),
                     changed=int((labels != data['original']).sum()))
        stats[arm] = dict(detection=state, fixed=fixed_state, matched=matched)
    return stats


def run_scene(scene, item, args, variants, names, stuff):
    with np.load(Path(f"{item['batch']}-grow") / f'{scene}_geometry.npz') as geo:
        xyz, edges = geo['xyz'], geo['edges']
    mesh = graph_for(xyz, edges)
    views, projects, frames = prepare_views(scene, item, xyz, args, variants, names, stuff)
    visibility = np.zeros(len(xyz), bool)
    for view in views['cache']:
        visibility[view.ids] = True
    gt, names_by_instance, _ = labels_for_scene(Path('mesh'), scene, xyz)
    truth = gt['instance']
    annotated = visibility & (truth >= 0)
    edge = edges[annotated[edges].all(axis=1)]
    gt_boundary = boundaries(truth, edge)
    field, oom = pixel_features(scene, item['batch'], refiner_frames(projects, views['cache']), len(xyz))
    cameras = np.asarray([p[2] for p in projects])
    result, representatives = {}, {}
    for k, group_views in views.items():
        start = time.monotonic()
        # Identical projected bitmaps and query identities with the same native embeddings yield identical masks.
        signature = tuple(v.query_ids.tobytes() for v in group_views)
        same = next((a for a in representatives.get(signature, ())
                     if all(np.array_equal(u.masks, v.masks) and np.array_equal(u.embeddings, v.embeddings)
                            for u, v in zip(views[a], group_views))), None)
        if same is not None:
            result[k] = {**result[same], 'same_as': same, 'seconds': 0.}
            print(f'{scene} K={k}: identical to {same}', flush=True)
            continue
        representatives.setdefault(signature, []).append(k)
        projected = [projected_anchors(v.masks, v.ids, mesh) for v in group_views]
        nodes, groups, masks, summary = associate(xyz, group_views, projected, cameras)
        original, soft, support, uncertain = baseline(masks, len(xyz))
        refiner = refiner_frames(projects, group_views, nodes, groups)
        args_in = [(n.view, n.query) for n in nodes]
        data, retries = refine_ownership(xyz, edges, visibility, original, soft, support,
                                        uncertain, groups, args_in, refiner, field)
        stage_seconds = time.monotonic() - start
        candidates = candidate_stats(projected, group_views, truth)
        state = mask_stats(data, len(groups), xyz, edge, gt_boundary, truth, annotated, visibility)
        result[k] = dict(**summary, anchors=candidates, masks=state, seconds=stage_seconds, retries=retries)
        np.savez_compressed(args.out / 'masks' / f'{scene}_{k}.npz', **data)
        print(f"{scene} K={k}: {len(nodes)} anchors, {len(groups)} groups, {stage_seconds:.1f}s", flush=True)
    return dict(frames=frames, results=result, visibility=float(visibility.mean()), field_retries=oom,
                instance_names=names_by_instance)


def aggregate(scenes, variants):
    result = {}
    for k in variants:
        rows = [scene['results'][k] for scene in scenes]
        frames = list(chain.from_iterable(scene['frames'] for scene in scenes))
        anchors = Counter()
        for row in rows:
            anchors.update({x: v for x, v in row['anchors'].items() if x != 'instances'})
        measures = {}
        for arm in ('original', 'odise', 'lseg', 'dual'):
            counts, fixed = Counter(), Counter()
            for row in rows:
                counts.update(row['masks'][arm]['detection'])
                fixed.update(row['masks'][arm]['fixed'])
            n = max(counts['gt_instances'], 1)
            matched = counts['matched_50']
            measures[arm] = dict(**counts, mean_best_iou=counts['best_iou_sum'] / n,
                                 recall25=counts['matched_25'] / n, recall50=matched / n,
                                 precision50=matched / max(counts['pred_masks'], 1),
                                 boundary50=counts['boundary_sum'] / max(counts['boundary_measured'], 1),
                                 boundary_failure_weighted=counts['boundary_sum'] / n,
                                 fixed=rates(fixed, True))
        result[k] = dict(**anchors, candidate_recall50=anchors['covered50'] / anchors['observations'],
                         candidate_best_iou=anchors['best_iou_sum'] / anchors['observations'],
                         mean_2d_masks=float(np.mean([r['masks'][k] for r in frames])),
                         mean_anchors=sum(r['nodes'] for r in rows) / len(frames),
                         seconds=sum(r['seconds'] for r in rows), masks=measures)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('v1-odise-candidate-diagnostic'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--caps', default='10,20,30,40,60,80,100')
    args = parser.parse_args()
    try:
        caps = tuple(dict.fromkeys(int(value) for value in args.caps.split(',')))
    except ValueError:
        parser.error('--caps requires a comma-separated list of integers')
    if not caps or any(not 1 <= k <= 100 for k in caps):
        parser.error('--caps must be between 1 and 100, the number of available queries')
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    scope = json.loads((args.raw / 'frames.json').read_text())['scenes']
    names = json.loads((args.out / 'ranks' / 'summary.json').read_text())['names']
    stuff = {str(region['category_name']) for scene, item in scope.items() for frame in item['frames']
             for region in region_metadata(ROOT / 'odise_features' / scene / f"{frame['frame']}_odise.npz")
             if not region['is_thing']}
    variants = ['cache', *(str(k) for k in caps)]
    (args.out / 'masks').mkdir(exist_ok=True)
    scenes = {scene: run_scene(scene, item, args, variants, names, stuff) for scene, item in scope.items()}
    replay = Counter()
    for scene in scenes.values():
        for f in scene['frames']:
            replay.update(f.get('cache_reproduction', {}))
    summary = dict(seconds=time.monotonic() - start, overlap_threshold=OVERLAP_THRESHOLD,
                   peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20, stuff=sorted(stuff),
                   repro=dict(replay), pooled=aggregate(list(scenes.values()), variants),
                   per_scene={k: aggregate([v], variants) for k, v in scenes.items()}, scenes=scenes)
    (args.out / 'metrics.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
