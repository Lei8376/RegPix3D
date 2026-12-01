"""Measure fixed ScanNet candidate matches against held-out instance and semantic labels."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch

from audit_mesh import load_labeled_mesh
from project import SCANNET

GROUPS = ('A', 'B', 'C', 'D', 'C_shuffled', 'D_shuffled')
PAIRS = (('B', 'A'), ('D', 'C'), ('C', 'A'), ('D', 'B'),
         ('D', 'A'), ('C', 'C_shuffled'), ('D', 'D_shuffled'))
SCORES = ('boundary_f1', 'boundary_precision', 'boundary_recall', 'mask_iou',
          'roi_iou', 'leakage', 'miss', 'roi_gt_coverage', 'geometric_roi_gt_coverage', 'roi_miss')
NYU20 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def labels_for_scene(root, scene, xyz):
    name = f'{scene}_vh_clean_2'
    path, = (SCANNET / 'scannet_3d').glob(f'*/{name}.pth')
    points, _, training_labels = torch.load(path, map_location='cpu', weights_only=False)
    vertices, _ = load_labeled_mesh(root / scene / f'{name}.labels.ply')
    if not np.array_equal(xyz, points) or not np.array_equal(xyz, vertices['xyz']):
        raise ValueError(f'{scene}: GT does not share vertex order')
    nyu = vertices['label'].astype(np.int32)
    remap = np.full(int(nyu.max()) + 1, 255, np.int32)
    for index, label in enumerate(NYU20):
        if label < len(remap):
            remap[label] = index
    if not np.array_equal(remap[nyu], training_labels):
        raise ValueError(f'{scene}: labeled PLY disagrees with packed semantic GT')
    directory = root / scene
    segments = json.loads((directory / f'{name}.0.010000.segs.json').read_text())
    aggregation = json.loads((directory / f'{scene}.aggregation.json').read_text())
    if (segments['sceneId'] != scene or aggregation['sceneId'].split('.')[-1] != scene
            or Path(aggregation['segmentsFile']).name.removeprefix('scannet.') != f'{name}.0.010000.segs.json'):
        raise ValueError(f'{scene}: ScanNet annotations do not refer to the same scene')
    segment_per_vertex = np.asarray(segments['segIndices'], dtype=np.int32)
    if len(segment_per_vertex) != len(xyz):
        raise ValueError(f'{scene}: segment table length differs from the mesh')
    labels = np.full(int(segment_per_vertex.max()) + 1, -1, np.int32)
    names = {}
    known_segments = set(segment_per_vertex.tolist())
    exact_instances = set()
    duplicate_instances = 0
    for region in aggregation['segGroups']:
        ids = np.asarray(region['segments'], dtype=np.int32)
        object_id = int(region['objectId'])
        signature = (region['label'], tuple(sorted(ids.tolist())))
        if signature in exact_instances:
            duplicate_instances += 1
            continue
        exact_instances.add(signature)
        if not set(ids.tolist()) <= known_segments or object_id in names or np.any(labels[ids] >= 0):
            raise ValueError(f'{scene}: invalid or overlapping ScanNet aggregation')
        labels[ids] = object_id
        names[object_id] = region['label']
    instances = np.full(len(xyz), -1, np.int32)
    valid_segments = segment_per_vertex >= 0
    instances[valid_segments] = labels[segment_per_vertex[valid_segments]]
    semantic = np.where(np.isin(nyu, NYU20), nyu, -1)
    audit = dict(vertices=len(xyz), segment_count=len(known_segments), instance_groups=len(names),
                 semantic_agreement=1., xyz_identical=True, duplicate_instance_groups=duplicate_instances,
                 instance_annotated=int((instances >= 0).sum()),
                 semantic20_annotated=int((semantic >= 0).sum()))
    return dict(instance=instances, semantic20=semantic), names, audit


def match_anchor(anchor, frame_visible, labels, cfg):
    labeled_anchor = labels[anchor]
    choices, hits = np.unique(labeled_anchor[labeled_anchor >= 0], return_counts=True)
    if not len(choices):
        return None, 0., 0
    seen = np.bincount(labels[frame_visible][labels[frame_visible] >= 0])
    iou = hits / (len(anchor) + seen[choices] - hits)
    valid = hits >= cfg['gt_match_intersection']
    if not valid.any():
        return None, float(iou.max()), int(hits.max())
    best = np.argmax(np.where(valid, iou, -1))
    return (int(choices[best]) if iou[best] >= cfg['gt_match_iou'] else None,
            float(iou[best]), int(hits[best]))


def boundary(mask, edges):
    return np.unique(edges[mask[edges[:, 0]] != mask[edges[:, 1]]])


def boundary_metrics(predicted, target, xyz, tolerance):
    if not len(target):
        return None, None, None
    if not len(predicted):
        return 0., 0., 0.
    xyz_pred, xyz_gt = xyz[predicted], xyz[target]
    precision = float(np.mean(cKDTree(xyz_gt).query(xyz_pred)[0] <= tolerance))
    recall = float(np.mean(cKDTree(xyz_pred).query(xyz_gt)[0] <= tolerance))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return f1, precision, recall


def duplicate_flags(predictions, threshold):
    seen = []
    flags = {}
    for name, prediction in predictions.items():
        flags[name] = False
        if not len(prediction):
            continue
        for earlier in seen:
            if min(len(earlier), len(prediction)) / max(len(earlier), len(prediction)) < threshold:
                continue
            overlap = len(np.intersect1d(earlier, prediction, assume_unique=True))
            if overlap / (len(earlier) + len(prediction) - overlap) >= threshold:
                flags[name] = True
                break
        seen.append(prediction)
    return flags


def evaluate_scene(scene, manifest, fused, projections, mesh, cfg):
    with np.load(fused / f'{scene}_geometry.npz', allow_pickle=False) as data:
        xyz, edges, visibility = data['xyz'], data['edges'], data['visibility']
    visible = visibility > 0
    tracks, instance_names, audit = labels_for_scene(mesh, scene, xyz)
    frame_ids = {}
    for frame in manifest['frames']:
        with np.load(projections / f'{scene}_{frame}_projection.npz', allow_pickle=False) as data:
            frame_ids[frame] = data['vertex_id']
    base_masks = {}
    metrics = []
    for candidate in manifest['candidates']:
        candidate_id = candidate['candidate']
        with np.load(fused / scene / f'{candidate_id}.npz', allow_pickle=False) as data:
            roi, anchor, known = data['roi'], data['anchor'], data['known']
            predictions = {group: data[f'hard_{group}'] for group in GROUPS}
        base_masks[candidate_id] = roi[predictions['A']]
        lookup = np.full(len(xyz), -1, np.int32)
        lookup[roi] = np.arange(len(roi))
        known_global = np.zeros(len(xyz), bool)
        known_global[roi] = known
        for track, labels in tracks.items():
            gt_id, anchor_iou, overlap = match_anchor(anchor, frame_ids[candidate['anchor_frame']],
                                                       labels, cfg)
            valid_edges = edges[(known_global & (labels >= 0))[edges].all(axis=1)]
            local_edges = lookup[valid_edges]
            gt_local = (labels[roi] == gt_id) & known
            gt_visible = int(np.count_nonzero((labels == gt_id) & visible))
            target_boundary = boundary(gt_local, local_edges)
            gt_in_roi = int(gt_local.sum())
            gt_in_geometric_roi = int(np.count_nonzero((labels[roi] == gt_id) & visible[roi]))
            for group, prediction in predictions.items():
                predicted_boundary = boundary(prediction, local_edges)
                evaluated_pred = prediction & (labels[roi] >= 0)
                n_pred = int(evaluated_pred.sum())
                n_correct = int((evaluated_pred & gt_local).sum())
                values = {key: None for key in SCORES}
                if gt_id is not None:
                    f1, precision, recall = boundary_metrics(
                        predicted_boundary, target_boundary, xyz[roi], cfg['boundary_tolerance_m'])
                    values.update(boundary_f1=f1, boundary_precision=precision, boundary_recall=recall,
                                  mask_iou=ratio(n_correct, n_pred + gt_visible - n_correct),
                                  roi_iou=ratio(n_correct, n_pred + gt_in_roi - n_correct),
                                  leakage=ratio(n_pred - n_correct, n_pred),
                                  miss=ratio(gt_visible - n_correct, gt_visible),
                                  roi_gt_coverage=ratio(gt_in_roi, gt_visible),
                                  geometric_roi_gt_coverage=ratio(gt_in_geometric_roi, gt_visible),
                                  roi_miss=ratio(gt_in_roi - n_correct, gt_in_roi))
                metrics.append(dict(scene=scene, candidate=candidate_id, track=track, group=group,
                                    anchor_frame=candidate['anchor_frame'], anchor_query=candidate['anchor_query'],
                                    matched=gt_id is not None, gt_id=gt_id,
                                    gt_name=instance_names.get(gt_id) if track == 'instance' else None,
                                    anchor_iou=anchor_iou, anchor_gt_overlap=overlap,
                                    empty=not prediction.any(), predicted_vertices=int(prediction.sum()),
                                    evaluated_vertices=n_pred, gt_visible=gt_visible,
                                    gt_in_known_roi=gt_in_roi, gt_in_geometric_roi=gt_in_geometric_roi,
                                    pred_boundary_vertices=len(predicted_boundary),
                                    gt_boundary_vertices=len(target_boundary), **values))
    duplicates = duplicate_flags(base_masks, cfg['duplicate_iou'])
    for row in metrics:
        row['base_duplicate'] = duplicates[row['candidate']]
    audit.update(triangle_edges=len(edges), visible=int(visible.sum()), visible_fraction=float(visible.mean()))
    return metrics, audit


def mean_rows(rows, score):
    values = [row[score] for row in rows if row[score] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows):
    output = dict(groups={}, paired={})
    for group in GROUPS:
        items = [row for row in rows if row['group'] == group]
        matched = [row for row in items if row['matched']]
        output['groups'][group] = dict(candidates=len(items), matched=len(matched),
                                        unmatched=len(items) - len(matched),
                                        boundary_measurable=sum(row['boundary_f1'] is not None for row in matched),
                                        empty=sum(row['empty'] for row in items),
                                        empty_matched=sum(row['empty'] for row in matched),
                                        duplicate_count=sum(row['base_duplicate'] for row in items),
                                        pred_boundary_vertices=sum(row['pred_boundary_vertices'] for row in matched),
                                        gt_boundary_vertices=sum(row['gt_boundary_vertices'] for row in matched),
                                        **{score: mean_rows(matched, score) for score in SCORES})
    index = {(row['scene'], row['candidate'], row['group']): row for row in rows}
    for left, right in PAIRS:
        deltas = {}
        for row in rows:
            if row['group'] != left:
                continue
            other = index[(row['scene'], row['candidate'], right)]
            for score in SCORES:
                if row[score] is not None and other[score] is not None:
                    deltas.setdefault(score, []).append(row[score] - other[score])
        output['paired'][f'{left}-{right}'] = {
            score: dict(n=len(vals), mean=float(np.mean(vals)), median=float(np.median(vals)),
                        positive=sum(v > 1e-12 for v in vals),
                        negative=sum(v < -1e-12 for v in vals))
            for score, vals in deltas.items()}
    for score in SCORES:
        deltas = []
        for scene, candidate, group in index:
            if group == 'A':
                a, b, c, d = (index[(scene, candidate, arm)][score] for arm in GROUPS[:4])
                if all(value is not None for value in (a, b, c, d)):
                    deltas.append((d - c) - (b - a))
        if deltas:
            output.setdefault('interaction', {})[score] = dict(
                n=len(deltas), mean=float(np.mean(deltas)))
    return output


def write_visual_case(row, tracks, fused, projections, output, kind):
    scene, frame, candidate = row['scene'], row['anchor_frame'], row['candidate']
    with Image.open(SCANNET / 'scannet_2d' / scene / 'color' / f'{frame}.jpg') as source:
        rgb = np.asarray(source.convert('RGB'))
    with np.load(projections / f'{scene}_{frame}_projection.npz', allow_pickle=False) as view:
        ids, uv = view['vertex_id'], view['uv']
    with np.load(fused / scene / f'{candidate}.npz', allow_pickle=False) as data:
        roi = data['roi']
        prediction = {group: roi[data[f'hard_{group}']] for group in GROUPS[:4]}
    labels = tracks[row['track']]
    u, v = np.rint(uv).astype(np.int32).T
    gt_mask = labels[ids] == row['gt_id']
    panels = [('RGB', rgb)]
    located = rgb.copy()
    located[v[gt_mask], u[gt_mask]] = [19, 232, 220]
    panels.append(('GT in anchor view', located))
    for group, vertices in prediction.items():
        image = rgb.copy()
        present = np.isin(ids, vertices, assume_unique=True)
        for points, color in ((gt_mask & ~present, [35, 165, 255]),
                              (present & ~gt_mask & (labels[ids] >= 0), [255, 55, 75]),
                              (present & gt_mask, [52, 245, 120])):
            image[v[points], u[points]] = color
        panels.append((group, image))
    width, height = rgb.shape[1] * 2, rgb.shape[0] * 2
    canvas = Image.new('RGB', (width * 3, (height + 24) * 2 + 48), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((7, 4), f'{scene}  frame {frame}  candidate {candidate}  {row["gt_name"] or row["gt_id"]}', fill='black')
    draw.text((7, 20), 'Green = overlap   Red = leakage   Blue = missed GT   Cyan = visible GT', fill='black')
    for index, (title, image) in enumerate(panels):
        x, y = index % 3 * width, index // 3 * (height + 24) + 48
        draw.text((x + 5, y), title, fill='black')
        canvas.paste(Image.fromarray(image).resize((width, height), Image.Resampling.NEAREST), (x, y + 24))
    canvas.save(output / f'{kind}_{scene}_{candidate}.png')


def cases_for_scene(metrics):
    by_candidate = {}
    for row in metrics:
        if row['track'] == 'instance' and row['boundary_f1'] is not None:
            by_candidate.setdefault(row['candidate'], {})[row['group']] = row
    rows = list(by_candidate.values())
    if not rows:
        return []
    gain = lambda item: item['D']['boundary_f1'] - item['A']['boundary_f1']
    best, worst = max(rows, key=gain), min(rows, key=gain)
    lowest = min(rows, key=lambda item: (item['D']['boundary_f1'], item['D']['mask_iou']))
    cases = [('improved', best)] if gain(best) > 0 else []
    cases.extend([('regression' if gain(worst) < 0 else 'low_boundary_f1',
                   worst if gain(worst) < 0 else lowest)])
    return [(kind, item['D'], gain(item)) for kind, item in cases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fused', type=Path, required=True)
    parser.add_argument('--projections', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    start = time.monotonic()
    manifest = json.loads((args.fused / 'manifest.json').read_text())
    cfg = manifest['config']
    output = dict(mode=manifest['mode'], config=cfg, scenes={}, aggregate={}, cases=[])
    rows = []
    for scene, payload in manifest['scenes'].items():
        metrics, audit = evaluate_scene(scene, payload, args.fused, args.projections, args.mesh, cfg)
        rows.extend(metrics)
        output['scenes'][scene] = dict(audit=audit,
                                        **{track: summarize([r for r in metrics if r['track'] == track])
                                           for track in ('instance', 'semantic20')})
        with np.load(args.fused / f'{scene}_geometry.npz', allow_pickle=False) as geometry:
            tracks = labels_for_scene(args.mesh, scene, geometry['xyz'])[0]
        for kind, row, delta in cases_for_scene(metrics):
            write_visual_case(row, tracks, args.fused, args.projections, args.out, kind)
            output['cases'].append(dict(kind=kind, scene=scene, candidate=row['candidate'],
                                        name=row['gt_name'], D_minus_A=delta))
    for track in ('instance', 'semantic20'):
        output['aggregate'][track] = summarize([r for r in rows if r['track'] == track])
    output['seconds'] = time.monotonic() - start
    (args.out / 'summary.json').write_text(json.dumps(output, indent=2, allow_nan=False))
    with (args.out / 'candidates.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
