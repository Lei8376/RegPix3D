"""Compare frozen cached masks and raw ODISE proposals on the same visible 3D instances."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from evaluate import labels_for_scene
from fuse import largest_component
from project import ROOT


ARMS = ('cached', 'raw40_objectness', 'raw100', 'raw_filtered40', 'raw_filtered_matched_budget',
        'cached_plus_2_raw', 'cached_plus_4_raw')
MIN_VISIBLE = 40


def projected_anchors(masks, ids, graph):
    rows = []
    for mask in masks:
        use = ids[mask]
        if len(use) < MIN_VISIBLE:
            rows.append(np.empty(0, dtype=ids.dtype))
            continue
        core = largest_component(graph, use)
        rows.append(core if len(core) >= MIN_VISIBLE else np.empty(0, dtype=ids.dtype))
    return rows


def select_deduplicated(anchors, sorted_ids, existing=(), maximum=None):
    keep = []
    accepted = list(existing)
    for q in sorted_ids:
        a = anchors[q]
        if not len(a):
            continue
        duplicate = False
        for b in accepted:
            cap = len(np.intersect1d(a, b, assume_unique=True))
            if cap >= .80 * (len(a) + len(b) - cap):
                duplicate = True
                break
        if not duplicate:
            keep.append(q)
            accepted.append(a)
            if len(keep) == maximum:
                break
    return keep


def frame_results(scene, frame, batch, raw, xyz, edges, truth, names):
    with np.load(Path(f'{batch}-projection') / f'{scene}_{frame}_projection.npz') as projection:
        ids = projection['vertex_id']
        u,v = np.rint(projection['uv']).astype(np.int32).T
    with np.load(ROOT / 'odise_features' / scene / f'{frame}_odise.npz') as cached:
        original = cached['masks'][:, v, u]
    with np.load(raw / f'{scene}_{frame}_queries.npz') as proposal:
        logits = proposal['mask_logits'].astype(np.float32)
        foreground = proposal['objectness']
    hard = logits >= 0
    quality = (expit(logits)*hard).sum(axis=(1,2)) / np.maximum(hard.sum(axis=(1,2)), 1)
    order = np.argsort(-(foreground*quality), kind='stable')
    a,b = edges.T
    graph = csr_matrix((np.ones(len(a)*2, bool), (np.r_[a,b], np.r_[b,a])), shape=(len(xyz),len(xyz)))
    old = [r for r in projected_anchors(original, ids, graph) if len(r)]
    queries = projected_anchors(hard[:, v, u], ids, graph)
    clean = select_deduplicated(queries, order)
    extras = [queries[q] for q in select_deduplicated(queries,order,existing=old,maximum=4)]
    arms = {'cached':old,
            'raw40_objectness':[queries[q] for q in order[:40] if len(queries[q])],
            'raw100':[r for r in queries if len(r)],
            'raw_filtered40':[queries[q] for q in clean[:40]],
            'raw_filtered_matched_budget':[queries[q] for q in clean[:len(old)]],
            'cached_plus_2_raw':old+extras[:2], 'cached_plus_4_raw':old+extras}
    values, count = np.unique(truth[ids], return_counts=True)
    rows = []
    for k, total in zip(values, count):
        if k < 0 or total < MIN_VISIBLE:
            continue
        row = dict(scene=scene, frame=frame, instance=int(k), name=names[k], visible=int(total))
        for name, candidates in arms.items():
            intersections = np.array([(truth[m]==k).sum() for m in candidates])
            sizes = np.array([len(m) for m in candidates])
            row[name] = float(np.max(intersections/(sizes+total-intersections), initial=0.))
        rows.append(row)
    return dict(scene=scene, frame=frame, cache_exported=len(original),
                anchor_counts={k:len(v) for k,v in arms.items()}), rows


def pooled(rows, frames):
    result = {}
    for name in ARMS:
        values = np.array([r[name] for r in rows])
        result[name] = dict(mean_best_iou=float(values.mean()), recall50=float((values>=.50).mean()),
                            average_anchor_masks=float(np.mean([f['anchor_counts'][name] for f in frames])))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    scope = json.loads((args.root/'frames.json').read_text())['scenes']
    frame_rows, instance_rows = [], []
    for scene, s in scope.items():
        batch = s['batch']
        with np.load(Path(f'{batch}-grow') / f'{scene}_geometry.npz') as geo:
            xyz, edges = geo['xyz'],geo['edges']
        gt, names, _ = labels_for_scene(Path('mesh'), scene, xyz)
        for f in s['frames']:
            frame, rows = frame_results(scene, f['frame'], batch, args.root/'raw', xyz, edges, gt['instance'], names)
            frame_rows.append(frame)
            instance_rows.extend(rows)
    out = dict(frames=frame_rows, instance_observations=len(instance_rows),
               pooled=pooled(instance_rows,frame_rows),
               by_scene={s:pooled([r for r in instance_rows if r['scene']==s],
                                  [f for f in frame_rows if f['scene']==s]) for s in scope},
               instance_frame_rows=instance_rows)
    (args.root/'candidate-metrics.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
