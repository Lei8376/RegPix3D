"""Measure mask ownership against fixed-instance and best-instance ScanNet references."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import boundary_metrics, labels_for_scene
from evaluate_unique_instances import boundaries, unique_mask_quality
from refine_full_view_masks import ARMS


def fixed_pairs(owner, gt, known, n_groups):
    codes, reference=np.unique(gt[known],return_inverse=True)
    assigned=owner[known]
    hit=assigned>=0
    pred_sizes=np.bincount(assigned[hit],minlength=n_groups)
    gt_sizes=np.bincount(reference)
    counts=np.bincount(assigned[hit]*len(codes)+reference[hit],
                       minlength=n_groups*len(codes)).reshape(n_groups,len(codes))
    iou=counts/np.maximum(pred_sizes[:,None]+gt_sizes[None,:]-counts,1)
    eligible=(counts>=20)&(iou>=.10)&(gt_sizes[None,:]>=40)
    ri,ci=linear_sum_assignment(-((min(iou.shape)+1)*eligible+iou))
    good=eligible[ri,ci]
    return dict(zip(ri[good],codes[ci[good]]))


def fixed_scores(owner, truth, known, pairs, sedges, truth_boundary, xyz, only=None):
    prediction=owner.copy()
    prediction[~known]=-1
    pred_boundary=boundaries(prediction,sedges)
    empty=np.empty(0,np.int32)
    result=Counter()
    for g,ref in pairs.items():
        if only is not None and ref not in only:
            continue
        a,b=prediction==g,(truth==ref)&known
        hit=int((a&b).sum())
        result['instances']+=1
        result['iou_sum']+=hit/max(int((a|b).sum()),1)
        result['leakage_sum']+=int((a&~b).sum())/max(int(a.sum()),1)
        result['missing_sum']+=int((b&~a).sum())/int(b.sum())
        result['truth_points']+=int(b.sum())
        result['true_points']+=hit
        result['leak_points']+=int((a&~b).sum())
        f1,precision,recall=boundary_metrics(pred_boundary.get(int(g),empty),
                                              truth_boundary.get(int(ref),empty),xyz,.05)
        if f1 is not None:
            result['boundaries']+=1
            result['f1_sum']+=f1
            result['bp_sum']+=precision or 0.
            result['br_sum']+=recall or 0.
        result['empty']+=not a.any()
    return dict(result)


def rates(x, fixed):
    if fixed:
        den=max(x.get('instances',0),1)
        edge=max(x.get('boundaries',0),1)
        return dict(iou=x.get('iou_sum',0)/den, leakage=x.get('leakage_sum',0)/den,
                    missing=x.get('missing_sum',0)/den, boundary_f1=x.get('f1_sum',0)/edge,
                    boundary_precision=x.get('bp_sum',0)/edge,boundary_recall=x.get('br_sum',0)/edge)
    return dict(best_iou=x['best_iou_sum']/max(x['gt_instances'],1),
                recall50=x['matched_50']/max(x['gt_instances'],1),
                boundary50=x['boundary_sum']/max(x['boundary_measured'],1))


def evaluate(data, scene, batch, source, mesh):
    with np.load(Path(f'{batch}-grow')/f'{scene}_geometry.npz') as geo:
        xyz,edges=geo['xyz'],geo['edges']
    gt,names,_=labels_for_scene(mesh,scene,xyz)
    truth=gt['instance']
    visible=data['known']&(truth>=0)
    edge=edges[visible[edges].all(axis=1)]
    boundary=boundaries(truth,edge)
    pairs=fixed_pairs(data['original'],truth,visible,source['groups'])
    chair=[i for i,n in names.items() if 'chair' in n.lower().split()]
    out={}
    for arm in ARMS:
        owner=data[arm]
        pieces=[np.flatnonzero(owner==g) for g in range(source['groups'])]
        stat={}
        for tag,domain,subset in [('full',truth>=0,None),('visible',visible,None),
                                  ('chair_full',truth>=0,chair)]:
            stat[tag]=unique_mask_quality(np.full(len(xyz),-1,np.int32),pieces,domain,truth,
                                          edge,boundary,xyz,.05,40,eligible_gt=subset)[0]
        stat['fixed']=fixed_scores(owner,truth,visible,pairs,edge,boundary,xyz)
        stat['chair_fixed']=fixed_scores(owner,truth,visible,pairs,edge,boundary,xyz,only=chair)
        out[arm]=stat
    example={}
    if scene=='scene0300_00':
        for arm in ARMS:
            original=data['original']
            target=truth==9
            group=int(np.bincount(original[target&(original>=0)]).argmax())
            predicted=(truth>=0)&(data[arm]==group)
            hit=int((predicted&target).sum())
            example[arm]=dict(group=group,true_points=hit,foreign_points=int((predicted&~target).sum()),
                              missed_points=int((target&~predicted).sum()),iou=hit/int((predicted|target).sum()))
    return out,example


def aggregate(scenes):
    result={}
    keys=next(iter(scenes.values()))['original']
    sample=np.random.default_rng(62310).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=2000)
    for arm in ARMS:
        result[arm]={}
        for domain in keys:
            is_fixed=domain.endswith('fixed')
            pool=Counter()
            for row in scenes.values():
                pool.update(row[arm][domain])
            record={**pool,**rates(pool,is_fixed),'ci':{}}
            for baseline in ('original','geometry','odise','lseg'):
                fields=list(pool)
                counts=np.asarray([[[row[k][domain].get(f,0) for f in fields] for k in (baseline,arm)]
                                   for row in scenes.values()])
                draws=np.einsum('bs,sak->bak',sample,counts)
                ref=[rates(dict(zip(fields,x)),is_fixed) for x in draws[:,0]]
                alt=[rates(dict(zip(fields,x)),is_fixed) for x in draws[:,1]]
                record['ci'][baseline]={k:np.quantile([b[k]-a[k] for a,b in zip(ref,alt)],[.025,.975]).tolist()
                                        for k in alt[0]}
            result[arm][domain]=record
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mesh',type=Path,default=Path('mesh'))
    args=p.parse_args()
    manifest=json.loads((args.source/'manifest.json').read_text())
    scenes,example={},{}
    for scene,source in manifest['scenes'].items():
        with np.load(args.source/f'{scene}.npz') as data:
            scenes[scene],case=evaluate(data,scene,manifest['batch'],source,args.mesh)
        example.update(case)
    args.out.write_text(json.dumps(dict(metrics=aggregate(scenes),scenes=scenes,chair_example=example),indent=2))


if __name__=='__main__':
    main()
