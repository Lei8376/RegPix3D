"""Evaluate size-aware ODISE weights on the frozen 48-room F3D comparison."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_f3d_expanded import banks, v1_target
from evaluate_v2_calibrated_local import one_batch
from evaluate_v2_fused_targets import gpu
from evaluate_v2_fusion_policy import summarize_counts
from evaluate_v2_visual_svd import confusion
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from sonata_full_data import ThermalGuard, save_json


VOCABS = ('20', '200')
ARMS = ('Residual075', 'UniformODISE', 'MildSize', 'Size', 'SizeAndViews')
DOMAINS = ('full_scene', 'shared_mask', 'small_mask', 'other_masks')
BOOST = .075
SMALL = .75
CAP = .25


def budgeted_bias(score, counts, boost=BOOST):
    low, high = 0., CAP/score.min()
    for _ in range(32):
        s = (low+high)/2
        if np.average(np.minimum(CAP,s*score),weights=counts) < boost:
            low = s
        else:
            high = s
    return np.minimum(CAP,high*score)


def mask_weight_evidence(data, camera):
    idx=data['strict']
    member=data['reliable'][idx]
    owners=data['owner'][idx]
    rows=np.flatnonzero(member)
    rows=rows[np.argsort(owners[rows],kind='stable')]
    blocks=np.split(rows,np.flatnonzero(np.diff(owners[rows]))+1)
    masks, counts, sizes, support=[], [], [], []
    matched, _, visible=camera
    for points in blocks:
        if not len(points):
            continue
        masks.append(owners[points[0]])
        counts.append(len(points))
        q=np.quantile(data['xyz'][idx[points]],(.05,.95),axis=0)
        sizes.append(np.linalg.norm(q[1]-q[0]))
        repeat=np.minimum(matched[points]/2,1)
        covered=matched[points]/visible[points].clip(min=1)
        support.append(np.mean(repeat*(.5+.5*np.minimum(covered,1))))
    return rows, np.asarray(masks, dtype=np.int32), np.asarray(counts), np.asarray(sizes), np.asarray(support)


def gains_for_masks(data, camera):
    idx=data['strict']
    member=data['reliable'][idx]
    owners=data['owner'][idx]
    rows,masks,counts,sizes,support=mask_weight_evidence(data,camera)
    gains={name:np.zeros(len(idx),np.float32) for name in ARMS[1:]}
    small=np.zeros(len(idx),bool)
    if not len(masks):
        return gains,small,{'masks':0,'points':0,'small_points':0,'gain':{}}
    inverse=np.full(len(data['groups']),-1,np.int32)
    inverse[masks]=np.arange(len(masks),dtype=np.int32)
    index=inverse[owners[member]]
    radial=1/(1+(sizes/SMALL)**2)
    size=budgeted_bias(radial,counts)
    by_mask={'UniformODISE':np.full(len(masks),BOOST),
             'MildSize':(size+BOOST)/2,'Size':size,
             'SizeAndViews':budgeted_bias(radial*(.5+.5*support),counts)}
    small[member]=sizes[index]<SMALL
    details={}
    for k,v in by_mask.items():
        mean=float(np.average(v,weights=counts))
        if not np.isclose(mean,BOOST,atol=1e-7):
            raise ValueError(f'{k} did not retain the fixed weight budget')
        tiny=sizes<SMALL
        details[k]={'mean':mean,
                    'small_mean':float(np.average(v[tiny],weights=counts[tiny])) if tiny.any() else None,
                    'other_mean':float(np.average(v[~tiny],weights=counts[~tiny])) if (~tiny).any() else None}
        gains[k][member]=v[index]
    return gains,small,{'masks':len(masks),'points':len(rows),
                        'small_points':int(small.sum()),'gain':details}


def score_scene(data, camera, projection, gains, small, batch):
    bases,covariance,queries,_,_=projection
    matched, odise, pixel_views=camera
    idx=data['strict']
    core=F.normalize(gpu(data['core']).float(),dim=1)
    regions=gpu(data['groups']).float()
    totals={d:{n:{m:np.zeros((3,int(n)),np.int64) for m in ARMS} for n in VOCABS}
            for d in DOMAINS}
    for first in range(0,len(idx),batch):
        sl=slice(first,first+batch)
        pts=idx[sl]
        group=gpu(data['owner'][pts]).long()
        reliable=data['reliable'][pts]
        pixel=F.normalize(gpu(data['pixel'][sl]).float(),dim=1)
        vectors,_,_=one_batch(
            regions[group.clamp_min(0)],gpu(data['odise_points'][sl]).float(),
            group>=0,gpu(data['have_odise'][pts]),
            gpu(matched[sl]),gpu(odise[sl]),bases,covariance,pixel,
            local_core=(core[group.clamp_min(0)],gpu(reliable)),
            pixel_views=gpu(pixel_views[sl]),odise_gains={k:gpu(v[sl]) for k,v in gains.items()})
        view={'full_scene':np.ones(len(pts),bool),'shared_mask':reliable,
              'small_mask':small[sl],'other_masks':reliable&~small[sl]}
        for n,q in queries.items():
            for name,z in vectors.items():
                guess=(z@q.T).argmax(1).short().cpu().numpy()
                for d,valid in view.items():
                    totals[d][n][name]+=confusion(guess,pts,data['truth'][n],int(n),valid)
    for n in VOCABS:
        truth=data['truth'][n]
        hist=np.bincount(truth[truth>=0],minlength=int(n))
        for name in ARMS:
            totals['full_scene'][n][name][0]=hist
    return {scope:{n:{m:a.tolist() for m,a in methods.items()} for n,methods in vocab.items()}
            for scope,vocab in totals.items()}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expanded',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frame-batch',type=int,default=2)
    p.add_argument('--batch',type=int,default=8192)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    base=json.loads((args.expanded/'summary.json').read_text())
    per=args.out/'scenes'
    per.mkdir(parents=True,exist_ok=True)
    models=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
    projection=banks()
    thermal=ThermalGuard()
    counts, diagnostics={}, {}
    start=time.monotonic()
    for scene in base['scenes']:
        path=per/f'{scene}.json'
        if path.is_file():
            row=json.loads(path.read_text())
        else:
            torch.cuda.reset_peak_memory_stats()
            data,images,camera,details=v1_target(scene,models,thermal,base['config']['frames'],args.frame_batch)
            del images
            gains, small, diagnostics_size=gains_for_masks(data,camera)
            batch=args.batch
            while True:
                try:
                    scores=score_scene(data,camera,projection,gains,small,batch)
                except torch.cuda.OutOfMemoryError:
                    if batch<=512:
                        raise
                    batch//=2
                    torch.cuda.empty_cache()
                else:
                    break
            row={'counts':scores,'details':dict(details,size=diagnostics_size,
                                                   gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)}
            del data
        for field in ('owner_sha256','shape_sha256','frames'):
            if row['details'][field]!=base['diagnostics'][scene][field]:
                raise ValueError(f'{scene} replay changed {field}')
        for domain in ('full_scene','shared_mask'):
            for n in VOCABS:
                for method in ('Residual075','UniformODISE'):
                    if row['counts'][domain][n][method]!=base['counts_by_scene'][scene][domain][n][method]:
                        raise ValueError(f'{scene} replay changed {method} counts in {domain}/{n}')
        if not path.is_file():
            save_json(path,row)
        counts[scene],diagnostics[scene]=row['counts'],row['details']
        print(f'{len(counts)}/{len(base["scenes"])} {scene} verified',flush=True)
    summary=dict(scenes=list(counts),counts_by_scene=counts,diagnostics=diagnostics,
                 metrics=summarize_counts(counts,projection[-1],ARMS),seconds=time.monotonic()-start,
                 fixed_average_odise_boost=BOOST,maximum_boost=CAP,small_mask_extent_m=SMALL,
                 size_measure='Diagonal of 3D bounding box between per-axis 5th and 95th percentiles',
                 support='For each room, matched point-weighted average gains on reliable V1 mask points')
    save_json(args.out/'summary.json',summary)


if __name__=='__main__':
    main()
