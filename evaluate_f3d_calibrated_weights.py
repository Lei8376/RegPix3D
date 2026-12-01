"""Check global and visual-evidence weights for a single jointly calibrated 768D feature."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_f3d_adapter_expand import point_mix_inputs
from evaluate_f3d_mask_size import SMALL, mask_weight_evidence
from evaluate_f3d_semantic_visibility import BASE, Completion, JointCalibration
from evaluate_f3d_weight_evidence_broad import scene_inputs
from evaluate_v2_fused_targets import gpu
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from export_sonata_v2_targets import checked_shape
from sonata_full_data import ROOT, ThermalGuard, save_json, split_lists
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth
from torch.nn import functional as F


COARSE = .5**1.55
FINE = 4.
ARMS = {'Fixed': (COARSE,FINE,'fixed',0.),
        'Coarse025': (.25,FINE,'fixed',0.),
        'Coarse045': (.45,FINE,'fixed',0.),
        'Coarse055': (.55,FINE,'fixed',0.),
        'Fine300': (COARSE,3.,'fixed',0.),
        'Fine350': (COARSE,3.5,'fixed',0.),
        'Fine450': (COARSE,4.5,'fixed',0.),
        'Fine500': (COARSE,5.,'fixed',0.),
        'Fine600': (COARSE,6.,'fixed',0.),
        'Size015': (COARSE,FINE,'size',.15),
        'Size030': (COARSE,FINE,'size',.30),
        'Views015': (COARSE,FINE,'views',.15),
        'Views030': (COARSE,FINE,'views',.30),
        'SizeViews015': (COARSE,FINE,'joint',.15),
        'SizeViews030': (COARSE,FINE,'joint',.30)}


def spatial_scores(data,cameras):
    rows,ids,count,size,agreement=mask_weight_evidence(data,cameras)
    signals={k:np.zeros(len(data['strict']),np.float32) for k in ('size','views','joint')}
    if len(ids):
        radial=1./(1.+(size/SMALL)**2)
        view=.5+.5*agreement
        owners=data['owner'][data['strict'][rows]]
        for name,signal in dict(size=radial,views=view,joint=radial*view).items():
            delta=signal-np.average(signal,weights=count)
            groups=np.zeros(len(data['groups']),np.float32)
            groups[ids]=delta/max(1e-7,np.abs(delta).max())
            signals[name][rows]=groups[owners]
            if not np.isclose(signals[name][rows].mean(),0.,atol=1e-7):
                raise ValueError(f'{name} changed the scene weight budget')
    return signals


def score(data,cam,truth,joint,batch):
    idx=data['strict']
    groups=gpu(data['groups']).float()
    core=F.normalize(gpu(data['core']).float(),dim=1)
    signals=spatial_scores(data,cam)
    totals={n:{arm:np.zeros((4,int(n)),np.int64) for arm in ARMS} for n in truth}
    for i in range(0,len(idx),batch):
        sl=slice(i,i+batch)
        x,oc,on,has,_=point_mix_inputs(data,sl,groups,core)
        terms=joint.terms(x,oc,on,has)
        for arm,(w20,w200,k,amp) in ARMS.items():
            pixel,reg20,reg200=terms
            if amp:
                adjust=1.+amp*gpu(signals[k][sl])
                feat=pixel+(w20*adjust)[:,None]*reg20+(w200*adjust)[:,None]*reg200
            else:
                feat=pixel+w20*reg20+w200*reg200
            for n,pred in joint.classify(feat).items():
                totals[n][arm]+=np.stack(confusion(pred,truth[n][idx[sl]],int(n)))
    for n in truth:
        y=truth[n]
        gt=np.bincount(y[y>=0],minlength=int(n))
        for arm in ARMS:
            totals[n][arm][0]=gt
    return totals


def additional_train_scenes(number, former_cohorts, train):
    previous={s for group in former_cohorts.values() for s in group}
    broader=Path('/data/checkpoints/sonata-v1-full/teacher-metrics/v2-f3d-weight-evidence-scannet-only-broad/plan.json')
    old=json.loads(broader.read_text())
    previous.update(old['train16']+old['train_full'])
    pilot=json.loads((BASE/'teacher-metrics/v2-mapped-pilot-check.json').read_text())
    previous.update(pilot['scene_ids'])
    excluded={s.split('_')[0] for s in previous}
    eligible=defaultdict(list)
    for scene in sorted(train):
        room=scene.split('_')[0]
        if room not in excluded:
            eligible[room].append(scene)
    rng=np.random.default_rng(21409)
    rooms=rng.choice(sorted(eligible),number,replace=False)
    return [str(rng.choice(eligible[room])) for room in rooms], sorted(excluded)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--additional-rooms',type=int,default=0)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    prior=BASE/'teacher-metrics/v2-semantic-improvement-pilot'
    manifest=json.loads((prior/'plan.json').read_text())
    cohorts=manifest['cohorts']
    train=set(split_lists()['train'])
    seed_fields={}
    if args.additional_rooms:
        scenes,excluded=additional_train_scenes(args.additional_rooms,cohorts,train)
        cohorts={'train_new':scenes}
        seed_fields={'room_sampling_seed':21409,'prior_train_rooms_excluded':excluded}
    assert all(s in train for g in cohorts.values() for s in g)
    files=prior/'joint-projection.npz'
    sha=sha256(files.read_bytes()).hexdigest()
    plan={'cohorts':cohorts,'all_views':True,'depth_m':.05,'arm_weights':{a:list(x) for a,x in ARMS.items()},
          'projection_sha256':sha,'completion':'same prior LSeg relative 2-camera supplement',
          'dynamic_evidence':'mask extent and repeated matched camera support, scene mean multiplier 1',**seed_fields}
    if (args.out/'plan.json').is_file() and json.loads((args.out/'plan.json').read_text())!=plan:
        raise ValueError('Saved pilot uses a different frozen budget or projection')
    save_json(args.out/'plan.json',plan)
    joint=JointCalibration.from_file(files)
    model=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
    labels=label_maps()
    thermal=ThermalGuard()
    with np.load('/data/checkpoints/sonata-v1-full/eval-text-banks.npz') as z:
        subsets={n:{'all':np.ones(int(n),bool)} for n in ('20','200')}
        subsets['200'].update({k:z[k] for k in ('head','common','tail')})
    records={}
    start=time.monotonic()
    membership=[x for scans in cohorts.values() for x in scans]
    for scene in membership:
        p=args.out/'scenes'/f'{scene}.json'
        if p.is_file():
            record=json.loads(p.read_text())
        else:
            tick=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            completion=None
            if args.additional_rooms:
                with np.load(ROOT/'train'/f'{scene}.npz',allow_pickle=False) as z:
                    completion=Completion(z['known'],ranges={'relative':np.inf})
            data,cam,meta=scene_inputs(scene,'train',True,model,thermal,args.out,reuse_train_mask=True,
                                       expansion_hook=completion.observe if completion else None)
            checked_shape(scene,data,meta)
            truth,_=train_ground_truth(scene,ROOT,labels)
            batch=8192
            while True:
                try:
                    counts=score(data,cam,truth,joint,batch)
                except torch.cuda.OutOfMemoryError:
                    if batch<=512:
                        raise
                    batch//=2
                    torch.cuda.empty_cache()
                else:
                    break
            reference=None
            if completion is not None:
                ids,pixel=completion.selected('relative',2)
                additional=joint.classify(joint.pixel_only(pixel))
            else:
                reference=json.loads((prior/'scenes'/f'{scene}.json').read_text())
            for n,by_arm in counts.items():
                if reference is None:
                    extra=np.stack(confusion(additional[n],truth[n][ids],int(n)))
                    extra[0]=0
                else:
                    before=reference['counts']['full'][n]
                    np.testing.assert_array_equal(by_arm['Fixed'],before['JointV1Scores'],err_msg=scene)
                    extra=np.asarray(before['Joint_LSeg_relative_2cam'])-np.asarray(before['JointV1Scores'])
                if np.any(extra<0) or np.any(extra[0]):
                    raise ValueError(f'{scene}: supplement changes base vertices')
                for a in by_arm:
                    by_arm[a]=(by_arm[a]+extra).tolist()
                if reference is not None:
                    np.testing.assert_array_equal(by_arm['Fixed'],before['Joint_LSeg_relative_2cam'],err_msg=scene)
            del data,completion
            record=dict(counts=counts,frames=len(meta['frames']),seconds=time.monotonic()-tick,
                        gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)
            save_json(p,record)
        records[scene]=record
        print(f'{len(records)}/{len(membership)} {scene} {record["frames"]} frames {record["seconds"]:.1f}s verified',flush=True)
    results={}
    for group,scans in (cohorts if args.additional_rooms else dict(cohorts,train_all32=list(records))).items():
        results[group]={n:{a:{key:metrics(np.sum([records[s]['counts'][n][a] for s in scans],axis=0),subset)
                             for key,subset in keys.items()} for a in ARMS} for n,keys in subsets.items()}
    save_json(args.out/'summary.json',dict(metrics=results,cohorts=cohorts,gpu_peak_mib=max(x['gpu_peak_mib'] for x in records.values()),
                                          seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
