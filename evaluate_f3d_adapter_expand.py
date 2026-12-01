"""Compare a direct generic adapter, ScanNet-only fitting, and their combined vocabulary."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as source
from evaluate_f3d_expanded import v1_target
from evaluate_f3d_mask_size import gains_for_masks
from evaluate_v2_fused_targets import gpu, load_scene
from evaluate_v2_fusion_policy import summarize_counts
from evaluate_v2_visual_svd import confusion
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from sonata_full_data import ROOT, ThermalGuard, save_json, split_lists


VOCABS = ('20','200')
ARMS = ('GenericDirect','ScanNetOnly','GenericPlusScanNet')
COLORS = ('red','yellow','green','cyan','blue','purple','black','white')


def adapters(frozen_maps=None):
    metrics=source.FULL/'teacher-metrics'
    heads_path=metrics/'v2-odise-benchmark-adapter/adapters.npz'
    with np.load(heads_path,allow_pickle=False) as archive:
        maps={label:tuple(archive[f'l14_{key}_{i}'] for i in range(3))
              for label,key in (('GenericDirect','generic'),('GenericPlusScanNet','augmented'))}
    with np.load(source.FULL/'eval-text-banks.npz',allow_pickle=False) as f:
        names=f['names20'].tolist()+f['names200'].tolist()
        subsets={n:{'all':np.ones(int(n),bool)} for n in VOCABS}
        subsets['200'].update({k:f[k] for k in ('head','common','tail')})
    only=list(dict.fromkeys(names))
    if frozen_maps is None:
        native,text,_=source.build_banks(names,only)
        score,_=source.score_adapters(text)
        maps['ScanNetOnly']=score['l14_768'][2]
    else:
        native,_,_=source.build_banks(names,[])
        with np.load(frozen_maps,allow_pickle=False) as archive:
            maps={arm:tuple(archive[f'{arm}_{i}'] for i in range(3)) for arm in ARMS}
    queries={'20':gpu(native[1][:20]),'200':gpu(native[1][20:])}
    color_prompts=[f'a {c} surface' for c in COLORS]
    other=('wooden surface','glass surface','stainless steel surface','ceramic surface',
           'woven texture','polished surface','rough surface','translucent surface',
           'the seat of a chair','a chair backrest','the leg of a table','a tabletop edge',
           'a rubber handle','a brass handle','an open drawer','a closed drawer')
    prompt=color_prompts+list(other)
    raw_b=source.encode('ViT-B/32',prompt)
    raw_l=source.encode(str(source.WEIGHTS/'ViT-L-14-336px.pt'),prompt)
    frozen=torch.load(source.WEIGHTS/'odise-caption.pth',map_location='cpu',mmap=True,weights_only=False)['model']
    word=frozen['word_head.text_proj.weight'].float().numpy()
    bias=frozen['word_head.text_proj.bias'].float().numpy()
    attribute=tuple(gpu(source.unit(x)) for x in (raw_b,raw_l,raw_l@word.T+bias))
    return {name:tuple(gpu(w) for w in maps[name]) for name in ARMS},queries,attribute,subsets,maps,only,prompt


def color_region_pairs(data, rgb):
    from matplotlib.colors import rgb_to_hsv

    idx=data['strict']
    owner=data['owner'][idx]
    known=data['reliable'][idx]
    hsv=rgb_to_hsv(rgb[idx].astype(np.float32)/255)
    hue,sat,value=hsv.T
    labels=np.full(len(idx),-1,np.int8)
    ranges=((.0,.035),(.095,.19),(.22,.39),(.43,.54),(.56,.69),(.72,.86))
    for k,(lo,hi) in enumerate(ranges):
        hue_range=(hue>=lo)&(hue<=hi)
        if k==0:
            hue_range|=hue>=.97
        labels[hue_range&(sat>=.59)&(value>=.30)]=k
    labels[value<=.20]=6
    labels[(sat<=.16)&(value>=.80)]=7
    use=np.flatnonzero(known & (labels>=0))
    use=use[np.argsort(owner[use],kind='stable')]
    parts=np.split(use,np.flatnonzero(np.diff(owner[use]))+1)
    pairs=[]
    for rows in parts:
        if len(rows)<70:
            continue
        count=np.bincount(labels[rows],minlength=len(COLORS))
        first,second=np.argsort(-count,kind='stable')[:2]
        if count[second]<30 or count[second]<.12*len(rows):
            continue
        pairs.append((int(owner[rows[0]]),int(first),int(second),
                      rows[labels[rows]==first],rows[labels[rows]==second]))
    return pairs


def point_mix_inputs(data, sl, groups, core):
    ids=data['strict'][sl]
    group=gpu(data['owner'][ids]).long()
    has_mask=group>=0
    valid=gpu(data['reliable'][ids])
    s=group.clamp_min(0)
    seen=gpu(data['have_odise'][ids])
    x=F.normalize(gpu(data['pixel'][sl]).float(),dim=1)
    x=x-.25*(x-core[s])*valid[:,None]
    local=gpu(data['odise_points'][sl]).float()
    ro=torch.where(has_mask[:,None],groups[s],local)
    o=torch.lerp(ro,local,.65*(has_mask&seen)[:,None].float())
    oc,on=(F.normalize(z,dim=1) for z in o.split((768,256),dim=1))
    return x,oc,on,has_mask|seen,valid


def measure_scores(data, cameras, rgb, setup, batch):
    maps, queries, (qb,ql,qn), subsets,*_=setup
    idx,owner=data['strict'],data['owner']
    reliable=data['reliable'][idx]
    gains,_,details=gains_for_masks(data,cameras)
    crops=color_region_pairs(data,rgb)
    gt={n:data['truth'][n] for n in VOCABS}
    groups=gpu(data['groups']).float()
    core=F.normalize(gpu(data['core']).float(),dim=1)
    totals={scope:{n:{m:np.zeros((3,int(n)),np.int64) for m in ARMS} for n in VOCABS}
            for scope in ('full_scene','shared_mask')}
    color={m:[] for m in ARMS}
    contrast={m:np.zeros((2,ql.shape[0]-len(COLORS)),np.float64) for m in ARMS}
    reference_norm=np.zeros(ql.shape[0]-len(COLORS),np.float64)
    per_mask={m:np.zeros((len(groups),ql.shape[0]-len(COLORS)),np.float64) for m in ARMS}
    ref_mask=np.zeros_like(next(iter(per_mask.values())))
    n_by_mask=np.zeros(len(groups),np.int64)
    for start in range(0,len(idx),batch):
        sl=slice(start,start+batch)
        ids=idx[sl]
        x,oc,on,has_odise,valid=point_mix_inputs(data,sl,groups,core)
        g=(2.5+2.5*(gpu(cameras[1][sl]).float()/4).clamp(0,1))*(1+gpu(gains['SizeAndViews'][sl]))
        g=g*has_odise
        # Compare held-out query scores with the uncompressed teacher formula.
        def centered(t):
            return t[:,len(COLORS):]-t[:,len(COLORS):].mean(1,keepdim=True)
        ref=centered(x@qb.T+g[:,None]*(.65*(oc@ql.T)+.35*(on@qn.T)))[valid]
        reference_norm+=ref.square().sum(0).cpu().numpy()
        present=owner[ids][reliable[sl]]
        np.add.at(ref_mask,present,ref.cpu().numpy())
        n_by_mask+=np.bincount(present,minlength=len(groups))
        for m,(a,b,c) in maps.items():
            feature=x@a+g[:,None]*(.65*(oc@b)+.35*(on@c))
            d=feature@ql.T
            if crops:
                color[m].append(d[:,:len(COLORS)].cpu().numpy())
            residual=centered(d)[valid]-ref
            contrast[m][0]+=residual.square().sum(0).cpu().numpy()
            np.add.at(per_mask[m],present,residual.cpu().numpy())
            for vocab,q in queries.items():
                pred=(feature@q.T).argmax(1).short().cpu().numpy()
                full=np.ones(len(ids),bool)
                for scope,use in (('full_scene',full),('shared_mask',reliable[sl])):
                    totals[scope][vocab][m]+=confusion(pred,ids,gt[vocab],int(vocab),use)
    for vocab in VOCABS:
        truth=gt[vocab]
        gt_count=np.bincount(truth[truth>=0],minlength=int(vocab))
        for v in totals['full_scene'][vocab].values():
            v[0]=gt_count
    den=n_by_mask.clip(min=1)[:,None]
    # Remove the scene's per-mask score means. Only within-instance detail remains.
    within_ref=np.maximum(reference_norm-(ref_mask**2/den).sum(0),0)
    for m in ARMS:
        contrast[m][1]=np.maximum(contrast[m][0]-(per_mask[m]**2/den).sum(0),0)
    probes=[]
    if crops:
        arrays={m:np.concatenate(seq,axis=0) for m,seq in color.items()}
        for mask,a,b,pos,neg in crops:
            margins={}
            for m,q in arrays.items():
                score=q[:,a]-q[:,b]
                margins[m]=float(score[pos].mean()-score[neg].mean())
            probes.append(dict(mask=mask,colors=(COLORS[a],COLORS[b]),
                               points=(len(pos),len(neg)), margins=margins))
    counts={scope:{n:{m:a.tolist() for m,a in arms.items()} for n,arms in terms.items()}
            for scope,terms in totals.items()}
    diagnostics=dict(size=details,reference_norm=reference_norm.tolist(),within_ref=within_ref.tolist(),
                     score_error={m:v.tolist() for m,v in contrast.items()},color_pairs=probes)
    return counts,diagnostics


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expanded',type=Path,required=True)
    p.add_argument('--plan',type=Path,help='Evaluate only predeclared official validation cohorts')
    p.add_argument('--frozen-adapters',type=Path,help='Load all three adapter arms without fitting')
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--frame-batch',type=int,default=2)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    per=args.out/'scenes'
    per.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    fixed=json.loads((args.expanded/'summary.json').read_text())
    setup=adapters(args.frozen_adapters)
    models=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
    thermal=ThermalGuard()
    counts,diagnostics={},{}

    entries=[]
    if args.plan is None:
        for suffix,geo in source.COHORTS:
            folder=source.ARCHIVE/f'full-view-refined-readout{suffix}'/'targets'
            entries.extend((f.stem,f,suffix,geo,'archive25') for f in sorted(folder.glob('*.npz')))
        entries.extend((n,None,None,None,'expanded48') for n in fixed['scenes'])
    else:
        plan=json.loads(args.plan.read_text())
        entries=[(n,None,None,None,label) for label,rooms in plan['cohorts'].items() for n in rooms]
        if not {e[0] for e in entries} <= set(split_lists()['val']):
            raise ValueError('Adapter comparison requires official validation scenes')
        if len({e[0].split('_')[0] for e in entries})!=len(entries):
            raise ValueError('Evaluation plan must use a single visit per room')
    print(f'{len(entries)} rooms in the evaluation plan',flush=True)
    for scene,path,suffix,geometry,cohort in entries:
        saved=per/f'{scene}.json'
        if saved.is_file():
            product=json.loads(saved.read_text())
        else:
            with np.load(ROOT/'val'/f'{scene}.npz',allow_pickle=False) as f:
                color=f['color200'] if 'coord200' in f and 'color200' in f else f['color']
            torch.cuda.reset_peak_memory_stats()
            if path is None:
                data,images,cam,meta=v1_target(scene,models,thermal,fixed['config']['frames'],args.frame_batch)
                del images
                if scene in fixed['diagnostics']:
                    for k in ('owner_sha256','shape_sha256','frames'):
                        if meta[k]!=fixed['diagnostics'][scene][k]:
                            raise ValueError(f'{scene} changed V1 masks, scores or frames')
            else:
                data=load_scene(path,suffix,geometry)
                with (np.load(source.ARCHIVE/'inputs'/geometry/f'{scene}_geometry.npz') as f,
                      np.load(path,allow_pickle=False) as z):
                    data['xyz']=f['xyz']
                    cam=tuple(z[k][data['strict']] for k in ('matched_cameras','odise_cameras','pixel_cameras'))
                meta={}
            if len(color)!=len(data['owner']):
                raise ValueError(f'{scene} uses a different vertex order for color')
            batch=args.batch
            while True:
                try:
                    by_scope,stats=measure_scores(data,cam,color,setup,batch)
                except torch.cuda.OutOfMemoryError:
                    if batch<=512:
                        raise
                    batch//=2
                    torch.cuda.empty_cache()
                else:
                    break
            product=dict(counts=by_scope,stats=stats,cohort=cohort,
                         mask=meta,gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)
            save_json(saved,product)
            del data
        if product['cohort']!=cohort:
            raise ValueError(f'{scene} cache refers to a different cohort')
        counts[scene],diagnostics[scene]=product['counts'],{
            'cohort':product['cohort'],'gpu_peak_mib':product['gpu_peak_mib'],**product['stats']}
        print(f'{len(counts)}/{len(entries)} {scene} {len(product["stats"]["color_pairs"])} color pairs',flush=True)
    _,_,_,subsets,maps,only,prompts=setup
    splits={entry[4]:{} for entry in entries}
    for scene in counts:
        splits[diagnostics[scene]['cohort']][scene]=counts[scene]
    summary=dict(scenes=list(counts),metrics={k:summarize_counts(rows,subsets,ARMS) for k,rows in splits.items()},
                 counts_by_scene=counts,diagnostics=diagnostics,scannet_names=only,query_probes=prompts,
                 seconds=time.monotonic()-start)
    save_json(args.out/'summary.json',summary)
    np.savez(args.out/'adapters.npz',**{f'{arm}_{i}':w for arm,heads in maps.items() for i,w in enumerate(heads)})


if __name__=='__main__':
    main()
