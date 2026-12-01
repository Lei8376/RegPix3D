"""Compare per-point V4 with core-weighted whole-A prototypes before overlap resolution."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluate_f3d_calibrated_weights import COARSE, FINE
from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_odise_point_and_surface import point_variants
from evaluate_v4_outside_A_semantics import apply_gray_completion
from evaluate_v4_point_or_b import choose_consensus, prepare_point_context
from evaluate_v4_point_semantics import sum_region_observations
from evaluate_v4_selected_holdout import score_labels
from evaluate_v4_threshold_sweep import load_scene
from evaluate_v4_view_semantics import V3, V4, VOCABS, readout
from sonata_full_data import save_json, split_lists
from sonata_teacher_readout import label_maps, metrics, train_ground_truth
from v4_view_semantics import calibrated_semantics


ARMS = ('point_v4', 'direct_no_A', 'whole_A_equal', 'whole_A_U70', 'whole_A_U90', 'whole_A_U70_fixed_overlap')
CHUNK = 4096


def prepare(scene, cache, joint):
    evidence, meta, xyz, frames, _, seen = load_scene(
        cache/'evidence', scene, dict(anchor_seed=374, anchors=1))
    idx = SceneAnchors(evidence, xyz, frames, indexed=True, indexed_proposals=True,
                       bank_device='cpu', prefetch_io=True)
    regions, _ = idx.schedule(first_only=False)
    data = region_arrays(regions, idx, False, seen)
    prepared = (meta, frames, data, idx.point_masks)
    geometry = (xyz, idx.graph)
    pixel_stats = idx.banks[2:]
    core = np.concatenate([np.isin(region.points, region.core) for region in regions])
    n_cores = sum(bool(len(region.core)) for region in regions)
    del idx, regions
    torch.cuda.empty_cache()
    ctx = prepare_point_context(scene, cache, evidence, joint, prepared=prepared,
                                geometry=geometry, pixel_stats=pixel_stats)
    return ctx, core, n_cores


def point_sources(ctx, joint):
    pixel, source = ctx['pixel'], ctx['source']
    raw = source.new_zeros((len(pixel), source.shape[1]))
    hits = np.zeros(len(pixel), np.int32)
    offset = 0
    for f in ctx['frames']:
        pos = f.query >= 0
        ids, q = f.ids[pos], f.query[pos]+offset
        for i in range(0,len(ids),CHUNK):
            sl = slice(i,i+CHUNK)
            ind = torch.as_tensor(ids[sl],device=raw.device,dtype=torch.long)
            raw.index_add_(0,ind,source[q[sl]])
        hits[ids]+=1
        offset+=len(f.masks)
    fused=ctx['mapped'].clone()
    supported=np.flatnonzero(hits>0)
    for i in range(0,len(supported),CHUNK):
        ids=supported[i:i+CHUNK]
        fused[ids]=calibrated_semantics(joint,pixel[ids],raw[ids])
    return raw,hits,fused


def prototype_sums(ctx, joint, core, raw, hits, direct):
    aa,pixels,source = ctx['aa'],ctx['pixel'],ctx['source']
    obs=ctx['observation']
    weight=np.bincount(obs[0],weights=obs[2],minlength=len(aa))
    count=len(core)
    keys=aa*2+core.astype(np.int32)
    dims=direct.shape[1]
    totals=direct.new_zeros((ctx['a_count']*2,dims+256))
    for i in range(0,count,CHUNK):
        end=min(count,i+CHUNK); sl=slice(i,end)
        ids=ctx['ids'][sl]
        observed = weight[sl]>0
        feature=direct[ids].clone()
        selected=np.flatnonzero(observed)
        if len(selected):
            regional=sum_region_observations(source,obs,i,end)[selected]
            pos=ids[selected]
            a,b=(normalize(s,dim=1) for s in regional.split((768,256),1))
            active=torch.ones(len(selected),dtype=torch.bool,device=totals.device)
            local,reg20,reg200=joint.terms(pixels[pos],a,b,active)
            feature[selected]=local+COARSE*reg20+FINE*reg200
            both=hits[pos]>0
            if both.any():
                sel=selected[both]
                p=pos[both]
                a_region=regional[both]/torch.as_tensor(weight[sl][sel],device=totals.device,dtype=torch.float32)[:,None]
                own=raw[p]/torch.as_tensor(hits[p],device=totals.device,dtype=torch.float32)[:,None]
                feature[sel]=calibrated_semantics(joint,pixels[p],.35*a_region+.65*own)
        index=torch.as_tensor(keys[sl],device=totals.device,dtype=torch.long)
        totals.index_add_(0,index,torch.cat((feature,ctx['native'][sl]),dim=1))
    sizes=np.bincount(keys,minlength=len(totals)).reshape(-1,2)
    return totals.reshape(-1,2,dims+256),sizes


def average(totals,sizes,core_share=None):
    device=totals.device
    masses=torch.as_tensor(sizes,device=device,dtype=torch.float32)
    if core_share is None:
        return totals.sum(1)/masses.sum(1).clamp_min(1)[:,None]
    means=totals/masses.clamp_min(1)[:,:,None]
    core=torch.where(masses[:,0]==0,1.,torch.where(masses[:,1]==0,0.,core_share))
    return (1-core[:,None])*means[:,0]+core[:,None]*means[:,1]


def conflict_choice(ctx,native):
    return choose_consensus(ctx['ids'],ctx['verts'],native,ctx['camera_seen'],ctx['kind'],ctx['agreement'],None)


def pool_at_vertices(ctx,baseline,direct,prototypes,choice):
    field=baseline.clone()
    verts=ctx['verts']
    field[verts]=direct[verts]
    loc=np.full(len(field),-1,np.int32)
    loc[verts]=np.arange(len(verts),dtype=np.int32)
    rows=np.flatnonzero(choice['keep'])
    owner=loc[ctx['ids'][rows]]
    counts=np.bincount(owner,minlength=len(verts))
    pooled=field.new_zeros((len(verts),field.shape[1]))
    for i in range(0,len(rows),CHUNK):
        sl=slice(i,i+CHUNK)
        ix=torch.as_tensor(owner[sl],device=field.device,dtype=torch.long)
        pooled.index_add_(0,ix,prototypes[ctx['aa'][rows[sl]]])
    supported=~choice['unresolved']&(counts>0)
    field[verts[supported]]=pooled[supported]/torch.as_tensor(counts[supported],device=field.device,dtype=torch.float32)[:,None]
    return field


def run(scene,cache,joint,maps):
    ctx,core,n_cores=prepare(scene,cache,joint)
    _,base,archive,_,_=point_variants(ctx,joint,CHUNK,keep_base=False,fill_grey=False)
    raw,hits,direct=point_sources(ctx,joint)
    totals,sizes=prototype_sums(ctx,joint,core,raw,hits,direct)
    del raw
    original=conflict_choice(ctx,ctx['native'])
    with np.load(V3/'geometry/train'/f'{scene}.npz',allow_pickle=False) as z:
        normals=z['normal']
    truth,_=train_ground_truth(scene,V3/'geometry',maps)
    multiplicity=np.bincount(ctx['ids'],minlength=len(base))
    strong=np.zeros(len(base),bool);strong[ctx['ids'][core]]=True
    unresolved=np.zeros(len(base),bool);unresolved[ctx['verts']]=original['unresolved']
    axes=dict(all=np.ones(len(base),bool),visible=ctx['visible'],in_A=multiplicity>0,
              single_A=multiplicity==1,overlap=multiplicity>1,original_unresolved=unresolved,
              core_U=strong,added_to_A=(multiplicity>0)&~strong, grey=~ctx['visible'])
    stats=dict(vertices=len(base), regions=ctx['a_count'], regions_with_U=n_cores,
               overlap=int((multiplicity>1).sum()),core_vertices=int(strong.sum()),
               noncore_vertices=int(axes['added_to_A'].sum()),original_unresolved=int(unresolved.sum()))
    report={}
    for a,share,fixed in (('point_v4',None,True),('direct_no_A',None,True),
                          ('whole_A_equal',None,False),('whole_A_U70',.70,False),
                          ('whole_A_U90',.90,False),('whole_A_U70_fixed_overlap',.70,True)):
        if a=='point_v4':
            field=base.clone()
        elif a=='direct_no_A':
            field=direct.clone()
        else:
            proto=average(totals,sizes,share)
            semantic,native=proto[:,:768].contiguous(),normalize(proto[:,768:],dim=1)
            choice=original if fixed else conflict_choice(ctx,native[ctx['aa']])
            stats[a+'_unresolved']=int(choice['unresolved'].sum())
            stats[a+'_changed_overlap_status']=int(np.count_nonzero(
                (multiplicity[ctx['verts']]>1)&(choice['unresolved']!=original['unresolved'])))
            field=pool_at_vertices(ctx,base,direct,semantic,choice)
        apply_gray_completion(ctx,normals,field,archive)
        report[a]=score_labels(readout(joint,field),truth,axes)
        del field
    return report,stats


def summarize(report, groups):
    rows=list(report['by_scene'].values())
    return {a:{n:{area:{k:metrics(v,m) | {'point_accuracy':
                            float(100*v[2,m].sum()/v[0,m].sum()) if v[0,m].sum() else None}
                         for k,m in groups[n].items()}
                      for area in rows[0]['counts'][a][n]
                      for v in [np.sum([r['counts'][a][n][area] for r in rows],axis=0)]}
                   for n in VOCABS} for a in ARMS}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=8)
    args=p.parse_args()
    torch.set_num_threads(2); torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.31)
    train=set(split_lists()['train'])
    cached=[]
    for path in (args.cache/'evidence').glob('*/capture.json'):
        j=json.loads(path.read_bytes())
        if path.parent.name in train and j['split']=='train':
            cached.append((j['vertices'],path.parent.name))
    scenes=[s for _,s in sorted(cached)[:args.count]]
    assert len(scenes)==args.count
    report=dict(scenes=scenes,split='official train, archived complete teacher captures',by_scene={},
                design='frozen masks, pre-overlap per-membership features, group means with U shares 0.70 and 0.90, fixed V4 gray donors')
    if args.out.exists():
        report=json.loads(args.out.read_bytes()); assert report['scenes']==scenes
    groups={n:{'all':np.ones(int(n),bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz',allow_pickle=False) as z:
        groups['200'].update({g:z[g] for g in ('head','common','tail')})
    joint=JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    maps=label_maps()
    for scene in scenes:
        if scene in report['by_scene']:continue
        start=monotonic()
        counts,stats=run(scene,args.cache,joint,maps)
        report['by_scene'][scene]=dict(counts=counts,stats=stats,seconds=monotonic()-start)
        report['metrics']=summarize(report,groups)
        save_json(args.out,report)
        print(scene,stats,{a:[round(report['metrics'][a][n]['all']['all']['mIoU'],3)
              for n in VOCABS] for a in ARMS},flush=True)
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
