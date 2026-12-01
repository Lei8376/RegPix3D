"""Evaluate and save semantic completion after an uncapped V2 export."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from build_sonata_v1_data import frame_inputs
from evaluate_f3d_semantic_visibility import Completion, JointCalibration
from evaluate_v2_additional_coverage import add_counts, classify_batches, read_json, summarize
from evaluate_v2_fused_targets import gpu
from export_dense import load_frozen_model
from export_sonata_v2_calibrated import VOCABS, load_subsets, retry
from export_sonata_v2_targets import SHAPE_FIELDS
from sonata_full_data import ROOT, ThermalGuard, save_json, save_npz
from sonata_teacher_readout import label_maps, train_ground_truth


def surface_completion(xyz, normals, owner, targets, seeds, features, *, donor_trace=None, batch_size=128):
    normals = normals.astype(np.float32)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    tree = cKDTree(xyz[seeds])
    output_ids, output_features = [], []
    for start in range(0, len(targets), batch_size):
        ids = targets[start:start+batch_size]
        # Query the full radius neighborhood. The outer loop just batches memory use.
        neighborhoods = tree.query_ball_point(xyz[ids], .075, workers=2, return_sorted=True)
        rows = np.repeat(np.arange(len(ids)), [len(row) for row in neighborhoods])
        if not len(rows):
            continue
        local = np.concatenate(neighborhoods).astype(np.intp)
        source = seeds[local]
        offset = xyz[ids[rows]] - xyz[source]
        alignment = np.abs(np.einsum('ij,ij->i', normals[source], normals[ids[rows]]))
        plane = np.abs(np.einsum('ij,ij->i', normals[source], offset))
        valid = (alignment >= .92) & (plane <= .015)
        rows, local, offset = rows[valid], local[valid], offset[valid]
        if not len(rows):
            continue
        distance = np.einsum('ij,ij->i',offset,offset)
        order = np.lexsort((local,distance,rows))
        first = order[np.r_[True, np.diff(rows[order]) != 0]]
        nearest = np.zeros(len(ids), dtype=np.intp)
        nearest[rows[first]] = local[first]
        owner_agrees = owner[seeds[local]] == owner[seeds[nearest[rows]]]
        ambiguous = np.zeros(len(ids), dtype=bool)
        ambiguous[rows[~owner_agrees]] = True
        keep = ~ambiguous[rows]
        rows, local = rows[keep], local[keep]
        if not len(rows):
            continue
        a = features[gpu(local)].float()
        b = features[gpu(nearest[rows])].float()
        agreement = (F.normalize(a,dim=1) * F.normalize(b,dim=1)).sum(1) >= .75
        supported = gpu(rows)[agreement].long()
        count = torch.bincount(supported,minlength=len(ids))
        good = count >= 3
        values = features.new_zeros((len(ids), features.shape[1]),dtype=torch.float32)
        values.index_add_(0,supported,a[agreement])
        output_ids.append(ids[good.cpu().numpy()])
        output_features.append(values[good] / count[good,None])
        if donor_trace is not None:
            accepted = (agreement & good[gpu(rows).long()]).cpu().numpy()
            donor_trace.append((ids[rows[accepted]], seeds[local[accepted]]))
    if not output_ids:
        return targets[:0], features[:0].float()
    return np.concatenate(output_ids), torch.cat(output_features)


def score_scene(scene, source, out, joint, model, thermal, maps, save_combined, odise_cache=None, save_targets=True):
    path = source/'pseudo-targets/train'/f'{scene}.npz'
    original = read_json(source/'teacher-metrics/train'/f'{scene}.json')
    with np.load(path,allow_pickle=False) as z:
        shape = {k:z[k] for k in SHAPE_FIELDS}
        saved, features = z['f3d_idx'],z['f3d']
    assert len(saved)==original['strict_visible']+original['additional_visible']
    assert len(saved)==original['stored_points']
    known, owner = shape['known'], shape['owner']
    still_uncovered = np.full(len(known),True)
    still_uncovered[saved] = False
    assert not np.any(still_uncovered & known)
    core = known[saved] & ~shape['uncertain'][saved] & (shape['soft'][saved]>=.8) & (owner[saved]>=0)
    new_ids, vectors = surface_completion(shape['coord'],shape['normal'],owner,np.flatnonzero(still_uncovered),
                                           saved[core],gpu(features[core]))
    surface_labels = retry(lambda batch: classify_batches(vectors,batch,joint))
    surface_saved_labels = retry(lambda batch: classify_batches(vectors,batch,joint,quantize=True))
    assert np.all(still_uncovered[new_ids]) and len(np.unique(new_ids))==len(new_ids)
    direct = Completion(known,ranges={'relative':np.inf})
    header = ROOT/'assets/train'/scene/f'{scene}.sens-header'
    replay = frame_inputs(scene,shape['coord'],header,None,*model,None,thermal,
                          depth_hook=direct.observe,odise_cache=odise_cache)
    np.testing.assert_array_equal(replay[3],known)
    del replay
    ids, pixels = direct.selected('relative',1)
    keep = still_uncovered[ids]
    ids,pixels = ids[keep],pixels[gpu(keep)]
    direct_labels = retry(lambda batch: classify_batches(pixels,batch,joint,convert=True))
    direct_saved = retry(lambda batch: classify_batches(pixels,batch,joint,convert=True,quantize=True))
    truth, _ = train_ground_truth(scene,ROOT,maps)
    confidence = np.zeros(len(known),bool)
    confidence[new_ids] = True
    redundant = confidence[ids]
    stored_points = 0
    if save_targets:
        ids_to_save = [saved,new_ids]
        features_to_save = [features,vectors.half().cpu().numpy()]
        if save_combined:
            ids_to_save.append(ids[~redundant])
            observed_pixels = pixels[gpu(~redundant)]
            features_to_save.extend(retry(lambda batch: [joint.pixel_only(chunk).half().cpu().numpy()
                                                         for chunk in observed_pixels.split(batch) if len(chunk)]))
        combined_idx = np.concatenate(ids_to_save).astype(np.int32)
        order = np.argsort(combined_idx)
        combined_feature = np.concatenate(features_to_save)[order]
        assert np.all(np.diff(combined_idx[order])>0) and np.isfinite(combined_feature).all()
        save_npz(out/'pseudo-targets/train'/path.name,**shape,f3d_idx=combined_idx[order],f3d=combined_feature)
        stored_points = len(combined_idx)
    report = {'new_surface_points':len(new_ids),'new_single_camera_points':len(ids),
              'overlap':int(redundant.sum()),'stored_points':stored_points,
              'stored_single_camera_points':int(np.count_nonzero(~redundant)) if save_targets and save_combined else 0}
    for scope, base_field, surface, observed in (
        ('dense','all_vertices',surface_labels,direct_labels),
        ('stored','stored_f3d_vertices',surface_saved_labels,direct_saved),
    ):
        base = {n:np.asarray(original[base_field][n]) for n in VOCABS}
        if scope=='stored':
            for n in VOCABS:
                base[n][0] = original['all_vertices'][n][0]
        scores = {arm:{n:v.copy() for n,v in base.items()}
                  for arm in ('v2','plus_surface','plus_single_camera','plus_surface_and_single_camera')}
        for arm in ('plus_surface','plus_surface_and_single_camera'):
            add_counts(scores[arm],surface,new_ids,truth)
        add_counts(scores['plus_single_camera'],observed,ids,truth)
        add_counts(scores['plus_surface_and_single_camera'],{n:v[~redundant] for n,v in observed.items()},ids[~redundant],truth)
        report[scope] = {a:{n:v.tolist() for n,v in m.items()} for a,m in scores.items()}
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    storage=parser.add_mutually_exclusive_group()
    storage.add_argument('--save-combined',action='store_true',help='Also store remaining valid one-camera projections.')
    storage.add_argument('--metrics-only',action='store_true',help='Score every arm without writing duplicate target arrays.')
    args = parser.parse_args()
    source,out = args.source,args.out
    if source.resolve()==out.resolve():
        parser.error('completion needs a separate output directory')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan = read_json(source/'export-plan.json')
    odise_cache = Path(plan['odise_cache']) if 'odise_cache' in plan else None
    assert all(plan[k] is None for k in ('strict_point_cap','additional_point_cap','frame_limit'))
    assert read_json(source/'status.json')['phase']=='complete'
    projection = source/'joint-projection.npz'
    assert sha256(projection.read_bytes()).hexdigest()==plan['query_basis_sha256']
    joint = JointCalibration.from_file(projection)
    model = load_frozen_model()
    thermal = ThermalGuard()
    maps = label_maps()
    _,subsets = load_subsets()
    scenes = plan['train_scenes']
    rows = []
    out.mkdir(parents=True,exist_ok=True)
    output_plan=dict(source=str(source.resolve()),scenes=scenes,
        surface=dict(radius_m=.075,tangent_m=.015,normal_cosine=.92,feature_cosine=.75,min_neighbors=3),
        additional_point_cap=None,arm_written=('plus_surface_and_single_camera' if args.save_combined else 'plus_surface'))
    if args.metrics_only:
        output_plan['arm_written']=None
    if (out/'plan.json').exists() and read_json(out/'plan.json')!=output_plan:
        parser.error('the output directory belongs to a different completion arm')
    save_json(out/'plan.json',output_plan)
    for i,s in enumerate(scenes,1):
        start=time.monotonic()
        path=out/'scenes'/f'{s}.json'
        row=read_json(path) if path.is_file() else score_scene(s,source,out,joint,model,thermal,maps,
                                                               args.save_combined,odise_cache,save_targets=not args.metrics_only)
        save_json(path,row)
        rows.append(row)
        print(f'{i}/{len(scenes)} {s}: {row["new_surface_points"]} surface, {row["new_single_camera_points"]} single-camera, '
              f'{time.monotonic()-start:.1f}s',flush=True)
    totals={k:sum(r[k] for r in rows) for k in ('new_surface_points','new_single_camera_points','overlap','stored_points')}
    save_json(out/'summary.json',dict(scenes=scenes,totals=totals,metrics=summarize(rows,subsets),thermal=thermal.summary()))
    if args.metrics_only:
        return
    save_json(out/'train-manifest.json',dict(split='official train',source=str(source.resolve()),feature_dim=768,
              scenes={s:dict(path=f'pseudo-targets/train/{s}.npz',stored_points=r['stored_points'],
                             surface_points=r['new_surface_points'],single_camera_points=r.get('stored_single_camera_points',0))
                      for s,r in zip(scenes,rows)}))
    for name in ('eval-text-banks.npz','joint-projection.npz'):
        destination=out/name
        if not destination.exists():
            destination.hardlink_to(source/name)


if __name__=='__main__':
    main()
