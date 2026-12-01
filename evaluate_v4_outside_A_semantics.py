"""Measure view agreement and reliable surface neighbors on visible points outside A."""

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import normalize

from complete_sonata_v2_visibility import surface_completion
from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_odise_point_and_surface import local_surface_graph, point_variants, prepare_scene
from evaluate_v4_point_or_b import LOCAL_FILL_SHARE, local_uncovered
from evaluate_v4_view_semantics import V3, V4, VOCABS, readout
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from sonata_full_data import ThermalGuard, save_json
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth
from sweep_v4_point_confidence_weights import projection_carriers
from v4_view_semantics import calibrated_semantics


ARMS = ('reference','half_odise','adaptive_views','neighbors','adaptive_and_neighbors')
CHUNK = 4096


def pair_agreement(length, count):
    # Mean cosine over distinct camera pairs. A single camera cannot verify itself.
    count = np.asarray(count, dtype=np.float32)
    return np.clip((length**2-count)/np.maximum(count*(count-1), 1), 0, 1)


def regional_views(ctx, ids):
    source = ctx['source']
    lookup = np.full(len(ctx['xyz']), -1, np.int32)
    lookup[ids] = np.arange(len(ids), dtype=np.int32)
    count = np.zeros(len(ids), np.int16)
    raw = source.new_zeros((len(ids), source.shape[1]))
    camera_sum, regional = torch.zeros_like(raw), torch.zeros_like(raw)
    camera_frames = defaultdict(list)
    offset = 0
    for frame in ctx['frames']:
        camera_frames[frame.camera].append((frame, offset))
        offset += len(frame.masks)
    for frames in camera_frames.values():
        camera_sum.zero_()
        seen = np.zeros(len(ids), bool)
        for frame, offset in frames:
            local = lookup[frame.ids]
            use = (local >= 0) & (frame.query >= 0)
            local, query = local[use], frame.query[use] + offset
            seen[local] = True
            for start in range(0, len(local), CHUNK):
                sl = slice(start,start+CHUNK)
                rows = torch.as_tensor(local[sl], device=source.device, dtype=torch.long)
                values = source[query[sl]]
                camera_sum.index_add_(0, rows, values)
                raw.index_add_(0, rows, values)
        count += seen
        rows = np.flatnonzero(seen)
        for start in range(0,len(rows),CHUNK):
            picks = rows[start:start+CHUNK]
            regional[picks] += torch.cat([normalize(x, dim=1) for x in camera_sum[picks].split((768,256),1)],1)
    cosine = (pair_agreement(regional[:, :768].norm(dim=1).cpu().numpy(),count)
              +pair_agreement(regional[:, 768:].norm(dim=1).cpu().numpy(),count))/2
    return raw, count, cosine


def view_variants(ctx, joint, field, ids):
    raw, count, coherence = regional_views(ctx, ids)
    pix_count = ctx['camera_count'][ids]
    pixel_agreement = pair_agreement(ctx['pixel_concentration'][ids], pix_count)
    # A stable regional observation can keep its contribution. Conflicting coverage and
    # missing corroboration reduce it, particularly when pixel views already agree.
    strength = np.clip(.75 + .50*coherence - .25*pixel_agreement, .45, 1.15)
    strength[count==1] = .50
    adaptive, half = field[ids].clone(), field[ids].clone()
    supported = np.flatnonzero(count>0)
    for start in range(0,len(supported),CHUNK):
        slots = supported[start:start+CHUNK]
        pixel = ctx['pixel'][ids[slots]]
        adaptive[slots] = calibrated_semantics(joint, pixel, raw[slots],
                                  torch.as_tensor(strength[slots,None],device=raw.device))
        half[slots] = calibrated_semantics(joint, pixel, raw[slots], .50)
    return adaptive, half, count, coherence, strength


def apply_gray_completion(ctx, normals, field, archive):
    """Keep full V4 coverage and prefer reliable same-surface donors where available."""
    visible = ctx['visible']
    owner = archive['group'].copy()
    owner[archive['unresolved'] | archive['semantic_conflict']] = -1
    reliable = visible & (archive['confidence'] >= .65) & (owner >= 0)
    donors = np.flatnonzero(reliable)
    grey = np.flatnonzero(~visible)
    carrier = projection_carriers(ctx['xyz'], ctx['graph'], visible)
    field[grey] = field[carrier[grey]]
    if len(donors):
        filled, vectors = surface_completion(ctx['xyz'], normals, owner, grey, donors, field[donors])
        field[filled] = vectors
    else:
        filled = grey[:0]
    return filled, owner, reliable


def surface_fields(ctx, normals, edges, field, archive, visible, outside):
    filled, owner, reliable = apply_gray_completion(ctx, normals, field, archive)

    # Reuse the same-A and LSeg-agreement tests in V4 on short surface-aligned paths.
    normals = normalize(torch.as_tensor(normals,dtype=torch.float32),dim=1).numpy()
    graph = local_surface_graph(ctx['xyz'], normals, edges, owner)
    proposals = torch.zeros_like(field)
    changed = local_uncovered(graph, ctx['xyz'], ctx['pixel'], normalize(field,dim=1), proposals, owner,
                              reliable, outside, ctx['camera_count'])
    proposals /= LOCAL_FILL_SHARE
    return field, proposals, changed, filled


def with_neighbors(values, proposals, eligible):
    updated = values.clone()
    old = values[eligible]
    donor = proposals[eligible]
    # The receiving point retains its own signal. Require joint-space consistency too.
    agreement = (normalize(old, dim=1)*donor).sum(1) >= .65
    idx = np.flatnonzero(eligible)[agreement.cpu().numpy()]
    updated[idx] = .80*values[idx] + .20*proposals[idx]*values[idx].norm(dim=1, keepdim=True)
    return updated, idx


def assess(base_prediction, ids, pred, truth, axes):
    result = {}
    for n in VOCABS:
        all_pred = base_prediction[n].copy()
        all_pred[ids] = pred[n]
        result[n] = {key:np.asarray(confusion(all_pred[mask],truth[n][mask],int(n))).tolist()
                     for key,mask in axes.items()}
    return result


def replay(scene, joint, model, encoder, thermal, bank_device, frame_batch, truth):
    with np.load(V4/'targets'/scene/'new-meta.npz',allow_pickle=False) as z:
        known, normals, edges = ~z['unobserved'], z['normal'], z['edges']
    net, transform = model
    with tempfile.TemporaryDirectory(prefix='v4-outside-A-',dir=V4/'staging') as work:
        capture(scene, Path(work), net.cuda(), transform, encoder.cuda(), thermal,
                frame_batch=frame_batch, prefetch_io=True,reference_geometry=V3/'geometry/train'/f'{scene}.npz')
        net.cpu(); encoder.cpu()
        torch.cuda.empty_cache()
        ctx = prepare_scene(scene, Path(work), joint, bank_device, keep_pixel_concentration=True)
        np.testing.assert_array_equal(ctx['visible'], known)
        _, field, archive, _, fallback = point_variants(ctx, joint, CHUNK)

    outside = known & ~ctx['all_a']
    ids = np.flatnonzero(outside)
    has_odise = np.zeros(len(known),bool)
    has_odise[fallback] = True
    adaptive, half, count, coherence, strength = view_variants(ctx, joint, field, ids)
    np.testing.assert_array_equal(count>0,has_odise[ids])
    field, proposals, local, filled = surface_fields(ctx, normals, edges, field, archive, known, outside)
    ref = field[ids]
    neighborhood, updated = with_neighbors(ref, proposals[ids], local[ids])
    combined, updated_combined = with_neighbors(adaptive, proposals[ids], local[ids])
    unsupported = ~known.copy()
    unsupported[filled] = False
    axes = dict(all=np.ones(len(known),bool), outside_A=outside, outside_A_with_ODISE=outside&has_odise,
                outside_A_no_ODISE=outside&~has_odise, grey=~known, unsupported_grey=unsupported)
    original = readout(joint,field)
    variants = (ref, half, adaptive, neighborhood, combined)
    counts = {arm:assess(original,ids,readout(joint,vectors),truth,axes) for arm,vectors in zip(ARMS,variants)}
    stats = dict(outside_A=len(ids), outside_with_odise=int((count>0).sum()), one_camera=int((count==1).sum()),
                 several_cameras=int((count>1).sum()), same_surface_grey=len(filled),
                 unsupported_grey=int(unsupported.sum()),
                 local_proposed=int(local.sum()), local_accepted=len(updated), adaptive_local_accepted=len(updated_combined),
                 high_agreement_odise=int(((count>1)&(coherence>.75)).sum()),
                 adaptive_mean_gain=float(strength[count>0].mean()) if (count>0).any() else None)
    return counts, stats


def summarize(by_scene, cohorts, groups):
    report = {}
    for key, scene_ids in dict(all=list(by_scene),**cohorts).items():
        records = [by_scene[s]['counts'] for s in scene_ids if s in by_scene]
        if records:
            report[key] = {}
            for arm in ARMS:
                arms = report[key][arm] = {}
                for n in VOCABS:
                    areas = {a:np.sum([r[arm][n][a] for r in records],axis=0) for a in records[0][arm][n]}
                    areas['all_same_surface_only'] = areas['all'].copy()
                    areas['all_same_surface_only'][1:] -= areas['unsupported_grey'][1:]
                    arms[n] = {area:{g:metrics(rows,mask) | {
                        'point_accuracy':float(100*rows[2,mask].sum()/rows[0,mask].sum()) if rows[0,mask].sum() else None}
                        for g,mask in groups[n].items()} for area,rows in areas.items()}
    return report


@torch.inference_mode()
def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument('--out',type=Path,required=True)
    args = opts.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    reference = json.loads((V4/'teacher-metrics/v4-odise-point-and-surface-train12.json').read_bytes())
    cohorts = reference['cohorts']
    report = dict(split='official train',cohorts=cohorts,by_scene={})
    if args.out.exists():
        report = json.loads(args.out.read_bytes())
        assert report['cohorts']==cohorts
    groups = {n:{'all':np.ones(int(n),bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz',allow_pickle=False) as z:
        groups['200'].update({g:z[g] for g in ('head','common','tail')})
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    model,encoder = load_frozen_model(),visual_encoder(Path('weights').resolve())
    thermal,maps = ThermalGuard(),label_maps()
    for scenes in cohorts.values():
        for scene in scenes:
            if scene in report['by_scene']:
                continue
            start = monotonic()
            truth,_ = train_ground_truth(scene,V3/'geometry',maps)
            try:
                counts,stats = replay(scene,joint,model,encoder,thermal,'cuda',4,truth)
            except torch.cuda.OutOfMemoryError:
                model[0].cpu();encoder.cpu()
                counts = None
            if counts is None:
                gc.collect();torch.cuda.empty_cache()
                counts,stats = replay(scene,joint,model,encoder,thermal,'cpu',1,truth)
            for n in VOCABS:
                np.testing.assert_array_equal(counts['reference'][n]['all'],
                                             reference['by_scene'][scene]['counts']['both_surface'][n])
            report['by_scene'][scene] = dict(counts=counts,stats=stats,seconds=monotonic()-start)
            report['metrics'] = summarize(report['by_scene'],cohorts,groups)
            save_json(args.out,report)
            print(len(report['by_scene']),scene,stats,{
                arm:[round(report['metrics']['all'][arm][n]['all']['all']['mIoU'],3) for n in VOCABS]
                for arm in ARMS},flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':
    main()
