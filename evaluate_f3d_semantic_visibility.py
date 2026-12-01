"""Compare visibility thresholds, semantic completion and main branch gains on fixed V1 masks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from compare_v2_semantic_spaces import build_banks
from evaluate_f3d_adapter_expand import point_mix_inputs
from evaluate_f3d_expanded import v1_target
from evaluate_v2_fused_targets import gpu, score_whiten, standardize
from evaluate_v2_joint_adapter import joint_basis
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from export_sonata_v2_targets import checked_shape
from sonata_full_data import ROOT, ThermalGuard, save_json, save_npz, split_lists
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth


TIGHT = {0.025: '2p5', 0.035: '3p5'}
RANGES = {'7p5': .075, '10': .10, '15': .15, 'relative': np.inf}
GAINS = {'V2_5cm': 1., 'ODISE_x0p25': .25, 'ODISE_x0p50': .50, 'ODISE_x1p50': 1.50}
BASE = Path('/data/datasets/sonata-v2')


class Completion:
    def __init__(self, known, ranges=None, accumulator_device='cuda'):
        self.ranges=RANGES if ranges is None else ranges
        self.device = torch.device(accumulator_device)
        self.vertices = np.flatnonzero(~known)
        self.lookup = np.full(len(known), -1, np.int32)
        self.lookup[self.vertices] = np.arange(len(self.vertices), dtype=np.int32)
        count = len(self.vertices)
        self.sum = {r: torch.zeros((count, 512), device=self.device) for r in self.ranges}
        self.camera_hits = {r: defaultdict(lambda: np.zeros(count, bool)) for r in self.ranges}

    def observe(self, name, camera, ids, strict, loose, err, features):
        rows = self.lookup[ids]
        eligible = loose & (rows >= 0)
        for arm, bound in self.ranges.items():
            use = eligible & (err <= bound)
            if not use.any():
                continue
            dst = rows[use]
            indices = torch.as_tensor(dst,device=self.device,dtype=torch.long)
            self.sum[arm].index_add_(0,indices,features[gpu(use)].to(self.device))
            self.camera_hits[arm][camera][dst] = True

    def exclude(self, known):
        rows=self.lookup[known]
        rows=rows[rows>=0]
        for cameras in self.camera_hits.values():
            for seen in cameras.values():
                seen[rows]=False

    def eligible_rows(self,arm,require):
        cameras=list(self.camera_hits[arm].values())
        count=np.sum(cameras,axis=0) if cameras else np.zeros(len(self.vertices),int)
        return np.flatnonzero(count>=require)

    def selected(self,arm,require):
        rows=self.eligible_rows(arm,require)
        indices=torch.as_tensor(rows,device=self.device)
        return self.vertices[rows],F.normalize(self.sum[arm][indices].to('cuda'),dim=1)

    def predictions(self, a, queries, joint):
        fill = {}
        for arm in self.ranges:
            for require in (1, 2):
                if arm in ('15', 'relative') and require == 1:
                    continue
                ids,pixels=self.selected(arm,require)
                f3d = pixels @ a
                predictions = {n: (f3d@q.T).argmax(1).short().cpu().numpy() for n,q in queries.items()}
                name=f'LSeg_{arm}cm_{require}cam' if arm!='relative' else f'LSeg_relative_{require}cam'
                fill[name]=(ids,predictions)
                if arm in ('10','relative') and require==2:
                    fill[f'Joint_{name}']=(ids,joint.classify(joint.pixel_only(pixels)))
        return fill


class JointCalibration:
    def __init__(self, output, source_queries, anchors):
        q,basis,rank,covariances=joint_basis(source_queries,anchors)
        mapped=q@basis
        self.set_projection(basis,mapped,covariances)
        rng=np.random.default_rng(1702)
        probes=tuple(F.normalize(gpu(rng.standard_normal((12,w),dtype=np.float32)),dim=1)
                     for w in (512,768,256))
        weights=gpu(np.linspace(2.5,5.,12,dtype=np.float32))
        example=self.fuse(*probes,weights>0,weights)['JointV1Scores']
        for n,sl,gain in (('20',slice(0,20),.5**1.55),('200',slice(20,None),4.)):
            px,clip,native=(standardize(x@gpu(t[sl]).T) for x,t in zip(probes,source_queries))
            expected=px+gain*(.65*clip+.35*native)
            torch.testing.assert_close(example@self.queries[n].T,expected,atol=2e-4,rtol=2e-4)
        save_npz(output,rank=np.asarray(rank),basis=basis,query=mapped,
                 **{f'cov_{i}_{j}':x for i,panel in enumerate(covariances) for j,x in enumerate(panel)})

    def set_projection(self,basis,queries,covariances):
        self.transforms=[tuple(block.split((512,768,256),dim=0)) for block in gpu(basis).split(1536,dim=0)]
        self.covs=[tuple(gpu(x) for x in panel) for panel in covariances]
        mapped=gpu(queries)
        self.queries={'20':mapped[:20],'200':mapped[20:]}

    @classmethod
    def from_file(cls,path):
        instance=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as z:
            covariance=[[z[f'cov_{i}_{j}'] for j in range(3)] for i in range(2)]
            instance.set_projection(z['basis'],z['query'],covariance)
        return instance

    def pixel_only(self, x):
        return self.project_source(x, 0)

    def project_source(self, x, source):
        return sum(score_whiten(x, v[source]) @ m[source] for m, v in zip(self.transforms, self.covs))

    def terms(self,x,oc,on,has):
        visual=(x,oc,on)
        terms=[]
        for matrices,covs in zip(self.transforms,self.covs):
            px,clip,native=(score_whiten(f,v)@m for f,v,m in zip(visual,covs,matrices))
            terms.append((px,(.65*clip+.35*native)*has[:,None]))
        (px20,reg20),(px200,reg200)=terms
        return px20+px200,reg20,reg200

    def fuse(self,x,oc,on,has,view_weight):
        pixel,reg20,reg200=self.terms(x,oc,on,has)
        return {
            'JointV1Scores':pixel + (.5**1.55)*reg20 + 4.*reg200,
            'JointViewScores':pixel + .45*reg20 + view_weight[:,None]*reg200,
        }

    def classify(self, features):
        return {n:(features@q.T).argmax(1).short().cpu().numpy() for n,q in self.queries.items()}


def classify(data, cameras, adapters, queries, gains, batch, joint=None):
    total = len(data['xyz'])
    codes = {name:{n:np.full(total,-1,np.int16) for n in queries} for name in gains}
    if joint is not None:
        codes.update({name:{n:np.full(total,-1,np.int16) for n in queries}
                      for name in ('JointV1Scores','JointViewScores')})
    idx = data['strict']
    groups = gpu(data['groups']).float()
    core = F.normalize(gpu(data['core']).float(),dim=1)
    a,b,c = adapters
    for i in range(0,len(idx),batch):
        sl = slice(i,i+batch)
        x,oc,on,has,_=point_mix_inputs(data,sl,groups,core)
        pixel=x@a
        region=.65*(oc@b)+.35*(on@c)
        view_weight=(2.5+2.5*(gpu(cameras[1][sl]).float()/4).clamp(0,1))*has
        for name,scale in gains.items():
            vector=pixel+(view_weight*scale)[:,None]*region
            for n,q in queries.items():
                codes[name][n][idx[sl]]=(vector @ q.T).argmax(1).short().cpu().numpy()
        if joint is not None:
            for name,vector in joint.fuse(x,oc,on,has,view_weight).items():
                for n,y in joint.classify(vector).items():
                    codes[name][n][idx[sl]]=y
    return codes


def predict(data,cameras,adapters,queries,gains,joint=None):
    batch=8192
    while batch>=512:
        try:
            return classify(data,cameras,adapters,queries,gains,batch,joint=joint)
        except torch.cuda.OutOfMemoryError:
            batch//=2
        torch.cuda.empty_cache()
    raise RuntimeError('Pointwise semantic readout still exceeds CUDA memory')


def design():
    rooms=defaultdict(list)
    for scene in sorted(split_lists()['train']):
        rooms[scene.split('_')[0]].append(scene)
    rng=np.random.default_rng(963)
    keys=rng.choice(sorted(rooms),32,replace=False)
    scenes=[str(rng.choice(rooms[k])) for k in keys]
    return {'train_tune20':scenes[:20], 'train_holdout12':scenes[20:]}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    cohorts=design()
    plan={'cohorts':cohorts,'depth_m':list(TIGHT),'completion_depth_m':{k:v for k,v in RANGES.items() if np.isfinite(v)},
          'relative_completion':'V1 inset and 25% relative-depth gate','branch_weights':GAINS,'frames':'all',
          'joint_calibration':'Single 768D vector, separate coarse/fine query subspaces, ScanNet20/200 names only'}
    plan_path=args.out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        raise ValueError('Existing output has a different plan')
    save_json(plan_path,plan)
    with np.load(BASE/'adapter-scannet20-200.npz') as z:
        adapters=tuple(gpu(z[k]) for k in ('lseg','maskclip','odise_native'))
    with np.load('/data/checkpoints/sonata-v1-full/eval-text-banks.npz') as z:
        names=z['names20'].tolist()+z['names200'].tolist()
        frozen_queries=tuple(np.concatenate((z[k+'20'],z[k+'200'])) for k in ('pixel','clip','native'))
        subsets={n:{'all':np.ones(int(n),bool)} for n in ('20','200')}
        subsets['200'].update({k:z[k] for k in ('head','common','tail')})
    readout,_,_=build_banks(names,[])
    _,anchors,_=build_banks(names,list(dict.fromkeys(names)))
    text=readout[1]
    queries={'20':gpu(text[:20]),'200':gpu(text[20:])}
    joint=JointCalibration(args.out/'joint-projection.npz',frozen_queries,anchors)
    model=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
    lookup=label_maps()
    thermal=ThermalGuard()
    records={}
    start=time.monotonic()
    for scene in [s for group in cohorts.values() for s in group]:
        path=args.out/'scenes'/f'{scene}.json'
        if path.is_file():
            row=json.loads(path.read_text())
        else:
            tick=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with np.load(ROOT/'train'/f'{scene}.npz',allow_pickle=False) as z:
                original_known=z['known']
            extension=Completion(original_known)
            with tempfile.TemporaryFile(dir=args.out) as fp:
                data,captured,cameras,meta=v1_target(scene,model,thermal,None,1,
                    frame_buffer=fp,split='train',reuse_train_mask=True,semantic_depth_limits=tuple(TIGHT),
                    expansion_hook=extension.observe)
                del captured
            checked_shape(scene,data,meta)
            truth,_=train_ground_truth(scene,ROOT,lookup)
            result=predict(data,cameras,adapters,queries,GAINS,joint=joint)
            baseline=result['V2_5cm']
            for d,name in TIGHT.items():
                common,counts=data['alternate_depth'][d]
                short=predict(common,counts,adapters,queries,{f'Tight_{name}':1.})
                result.update(short)
                result[f'Tight_{name}_fallback5']={n:np.where(x>=0,x,baseline[n]) for n,x in short[f'Tight_{name}'].items()}
            for name,(ids,scored) in extension.predictions(adapters[0],queries,joint).items():
                source=result['JointV1Scores'] if name.startswith('Joint_') else baseline
                full={n:x.copy() for n,x in source.items()}
                for n in full:
                    full[n][ids]=scored[n]
                result[name]=full
            del extension,data
            domains={'full':np.ones(len(original_known),bool)}
            for name in TIGHT.values():
                domains[f'common_{name}']=result[f'Tight_{name}']['20']>=0
            totals={scope:{n:{} for n in truth} for scope in domains}
            for scope,domain in domains.items():
                for n,y in truth.items():
                    for arm,arm_labels in result.items():
                        if scope!='full' and arm not in ('V2_5cm',scope.replace('common','Tight')):
                            continue
                        totals[scope][n][arm]=np.stack(confusion(arm_labels[n][domain],y[domain],int(n))).tolist()
            reference=json.loads((BASE/'teacher-metrics/train'/f'{scene}.json').read_text())
            if any(totals['full'][n]['V2_5cm'][:3]!=reference['all_vertices'][n] for n in queries):
                raise ValueError(f'{scene}: 5 cm baseline differs from completed V2')
            row=dict(counts=totals,meta=meta,seconds=time.monotonic()-tick,
                     gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)
            save_json(path,row)
        records[scene]=row
        print(f'{len(records)}/32 {scene} {len(row["meta"]["frames"])} frames {row["seconds"]:.1f}s',flush=True)
    totals={}
    for label,scenes in dict(cohorts,train_all32=list(records)).items():
        counts={}
        for scope,sample in records[scenes[0]]['counts'].items():
            counts[scope]={n:{a:np.sum([records[s]['counts'][scope][n][a] for s in scenes],axis=0)
                              for a in values} for n,values in sample.items()}
        totals[label]={scope:{n:{a:{k:metrics(v,mask) for k,mask in subsets[n].items()}
                                  for a,v in values.items()} for n,values in by_vocab.items()}
                       for scope,by_vocab in counts.items()}
    save_json(args.out/'summary.json',dict(metrics=totals,cohorts=cohorts,seconds=time.monotonic()-start,
                                          peak_mib=max(x['gpu_peak_mib'] for x in records.values()),
                                          thermals=thermal.summary()))


if __name__=='__main__':
    main()
