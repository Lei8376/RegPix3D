"""Test visual-only LSeg discrimination on the exact raw-mask disagreement cohort."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import torch

from audit_layout_membership import average_precision
from disputed_point_fusion import CONFIG as CUDA_SCORING, cuda_visual_scores
from evaluate import labels_for_scene
from evaluate_unique_instances import anchor_truth
from fuse import View, normalized
from instance_expand_graph import viewpoint_clusters
from local_edge_cut import owners
from measure_projected_mask_disagreement import BATCHES, Frame, collection_for, compute_masks, table_or_chair

CONFIG=dict(neighbors=8,radius_m=.20,independent_reference_groups=1,min_scoring_groups=2,
            pixel_strength=.20)
ARMS=('Votes','Distance','LSeg','VotesPlusDistance','VotesPlusLSeg','VotesPlusShuffled')
COLUMNS=('covered','explicit_competitor','gt_relation','votes','distance','lseg','pose_groups',
         'votes_plus_distance','votes_plus_lseg','votes_plus_shuffled','positive_votes',
         'negative_votes','positive_lseg_groups','negative_lseg_groups','vertex_id','group_id')


def visible_references(collection,frames,clusters,xyz,indices):
    # Geometry references are computed on other pose groups than the one being scored.
    n=len(xyz)
    count=int(max(clusters.values()))+1
    positive=np.zeros((count,n),bool)
    negative=np.zeros_like(positive)
    for f,arr in collection.items():
        pose=clusters[f]
        frame=frames[f]
        region=np.unique(np.concatenate([frame.region_points[k] for k in arr]))
        other=frame.assigned[~np.isin(frame.assigned,region,assume_unique=True)]
        positive[pose,region]=True
        negative[pose,other]=True
    agreement=(~negative.any(axis=0),~positive.any(axis=0))
    # Use mask/view votes with visible-but-unassigned pixels abstaining.
    pos_votes=np.zeros(len(indices),np.int16)
    neg_votes=np.zeros_like(pos_votes)
    for f,idx in collection.items():
        frame=frames[f]
        mask=np.unique(np.concatenate([frame.region_points[k] for k in idx]))
        belongs=np.isin(indices,mask,assume_unique=True)
        assigned=np.isin(indices,frame.assigned,assume_unique=True)
        pos_votes+=belongs
        neg_votes+=assigned&~belongs
    prior=pos_votes/np.maximum(pos_votes+neg_votes,1)
    return positive,negative,agreement,prior,pos_votes,neg_votes


def per_group(scene,group,target,collection,prepared,views,features,pose,xyz,truth,names,rng,cohort):
    _,roi,kind=compute_masks(collection,prepared)
    disputed=roi[kind['co_visible_conflict']]
    known_other=kind['conflict_other_mask'][kind['co_visible_conflict']]
    result=dict(scene=scene,group=group,category=names[target],cohort=cohort,
                disputed=len(disputed),pixel_support=0,with_mask_dispute=int(known_other.sum()),
                pixel_support_mask_dispute=0,gpu_retries=0,visible_valid_ref_evaluations=0)
    if not len(disputed):
        return result,np.empty((0,len(COLUMNS))),[]
    post,pre,clean,prior,positive,negative=visible_references(collection,prepared,pose,xyz,disputed)
    adjusted=np.zeros((len(post),len(disputed)),np.float32)
    distance=adjusted.copy()
    support=np.zeros_like(adjusted,dtype=np.int16)
    tested=0
    retries=0
    frame_diagnostics=[]
    k=CONFIG['neighbors']
    distinct=np.arange(len(post))
    # Local candidate search around the whole set of disputed points bounds memory.
    x=xyz[disputed]
    floor=x.min(axis=0)-CONFIG['radius_m']
    ceil=x.max(axis=0)+CONFIG['radius_m']
    around=((xyz>=floor)&(xyz<=ceil)).all(axis=1)
    # Keep all contested points out of the reference pools, including visible blank conflicts.
    around[disputed]=False
    for f in collection:
        heldout=pose[f]
        v=views[f]
        pix=features[f]
        target_ref=around & clean[0] & (post[distinct!=heldout].sum(axis=0)>=CONFIG['independent_reference_groups'])
        outside_ref=around & clean[1] & (pre[distinct!=heldout].sum(axis=0)>=CONFIG['independent_reference_groups'])
        target_refs=np.flatnonzero(target_ref&(v.lookup>=0))
        other_refs=np.flatnonzero(outside_ref&(v.lookup>=0))
        candidates=np.flatnonzero(v.lookup[disputed]>=0)
        fd=dict(scene=scene,group=group,frame=f,pose=heldout,visible=len(candidates),local_refs=0,
                separable=0,labeled=0,true_correct=0,false_correct=0,gt_true=0,gt_false=0)
        frame_diagnostics.append(fd)
        if not len(candidates) or min(len(target_refs),len(other_refs))<k:
            continue
        keep=np.ones(len(candidates),bool)
        locations=[]
        pd=[]
        for bank in (other_refs,target_refs):
            d,ix=cKDTree(xyz[bank]).query(xyz[disputed[candidates]],k=k)
            keep&=d[:,-1]<=CONFIG['radius_m']
            locations.append(v.lookup[bank[ix]])
            pd.append(d.mean(axis=1))
        indices=candidates[keep]
        fd['local_refs']=len(indices)
        tested+=len(indices)
        if not len(indices):
            continue
        visual,usable,extra=cuda_visual_scores(pix,v.lookup[disputed[indices]],
                                               locations[0][keep],locations[1][keep])
        retries+=extra
        rows=indices[usable]
        pdiff=np.clip((pd[0]-pd[1])/CONFIG['radius_m'],-1,1)
        scores=visual[usable]
        adjusted[heldout,rows]+=scores
        distance[heldout,rows]+=pdiff[keep][usable]
        support[heldout,rows]+=1
        ver=truth[disputed[rows]]
        gt_true=ver==target
        gt_false=(ver>=0)&~gt_true
        fd.update(separable=len(rows),labeled=int((ver>=0).sum()),true_correct=int(((scores>0)&gt_true).sum()),
                  false_correct=int(((scores<=0)&gt_false).sum()),gt_true=int(gt_true.sum()),
                  gt_false=int(gt_false.sum()))
    div=(support>0).sum(axis=0)
    sep=div>=CONFIG['min_scoring_groups']
    pixel=(adjusted/np.maximum(support,1)).sum(axis=0)/np.maximum(div,1)
    dist=(distance/np.maximum(support,1)).sum(axis=0)/np.maximum(div,1)
    fake=pixel.copy()
    for k in range(5):
        members=np.flatnonzero(sep&(np.minimum((5*prior).astype(int),4)==k))
        fake[members]=rng.permutation(pixel[members])
    cls=truth[disputed]
    is_self=cls==target
    same=np.array([g>=0 and g!=target and names[int(g)]==names[target] for g in cls])
    labelled=cls>=0
    subtype=np.where(is_self,1,np.where(same,2,np.where(labelled,3,0)))
    out=np.column_stack((sep.astype(int),known_other.astype(int),subtype,prior,dist,pixel,div,
                         prior+CONFIG['pixel_strength']*dist,prior+CONFIG['pixel_strength']*pixel,
                         prior+CONFIG['pixel_strength']*fake,positive,negative,
                         (adjusted>0).sum(axis=0),(adjusted<0).sum(axis=0),disputed,
                         np.full(len(disputed),group)))
    result.update(pixel_support=int(sep.sum()),pixel_support_mask_dispute=int((sep&known_other).sum()),
                  gpu_retries=retries,visible_valid_ref_evaluations=tested)
    return result,out,frame_diagnostics


def at_recall(values,truth,request):
    order=np.argsort(-values,kind='stable')
    v=values[order]
    obs=truth[order]
    ends=np.r_[np.flatnonzero(np.diff(v)),len(v)-1]
    tp=obs.cumsum()[ends]
    fp=ends+1-tp
    wanted=truth.sum()*request
    reached=np.searchsorted(tp,wanted)
    fraction=0
    if reached>0:
        previous_tp,previous_fp=tp[reached-1],fp[reached-1]
    else:
        previous_tp=previous_fp=0
    if tp[reached]>previous_tp:
        fraction=(wanted-previous_tp)/(tp[reached]-previous_tp)
    return float(previous_fp+fraction*(fp[reached]-previous_fp))


def area(scores,target):
    pos=target.sum()
    neg=(~target).sum()
    if not (pos and neg):
        return None
    ranks=rankdata(scores)
    return float((ranks[target].sum()-pos*(pos+1)/2)/(pos*neg))


def ranking(score,truth):
    return dict(auc=area(score,truth),ap=average_precision(score,truth),
                false_positive_at_recall={str(r):at_recall(score,truth,r) for r in (.50,.75,.90)})


def facets(data):
    return {
        'all': np.ones(len(data),bool),
        'explicit_competitor': data[:,1]>0,
        'visible_blank_only': data[:,1]==0,
        'target_vs_same_class': data[:,2]!=3,
        'target_vs_other_classes': data[:,2]!=2,
    }


def calculate(data):
    if not len(data):
        return dict(points=0)
    working=data[(data[:,0]>0)&(data[:,2]>0)]
    results={}
    for name,include in facets(working).items():
        chosen=working[include]
        truth=chosen[:,2]==1
        hit=int(truth.sum())
        miss=len(truth)-hit
        stats=dict(labelled=len(truth),target=hit,foreign=miss)
        if hit and miss:
            predictions={arm:ranking(chosen[:,col],truth) for arm,col in zip(ARMS,(3,4,5,7,8,9))}
            s=chosen[:,5]>0
            stats['lseg_threshold_zero']=dict(correct_target=int((s&truth).sum()),
                correct_foreign=int((~s&~truth).sum()),wrong_added=int((s&~truth).sum()),
                wrong_excluded=int((~s&truth).sum()))
            stats['scores']=predictions
        results[name]=stats
    return dict(points=len(data),pixel_covered=int((data[:,0]>0).sum()),
                explicit_total=int((data[:,1]>0).sum()),
                explicit_covered=int(((data[:,0]>0)&(data[:,1]>0)).sum()),metrics=results)


def fallback_metrics(data):
    labelled=data[data[:,2]>0]
    scores={}
    for name,include in facets(labelled).items():
        chosen=labelled[include]
        truth=chosen[:,2]==1
        if not truth.any() or truth.all():
            continue
        votes=chosen[:,3]
        covered=chosen[:,0]>0
        scores[name]=dict(labelled=len(truth),target=int(truth.sum()),foreign=int((~truth).sum()),
                          scores={'Votes':ranking(votes,truth),
                                  **{arm:ranking(np.where(covered,chosen[:,col],votes),truth)
                                     for arm,col in zip(ARMS[3:],(7,8,9))}})
    return scores


def consistent_sign(data):
    covered=data[(data[:,0]>0)&(data[:,2]>0)]
    result={}
    for name,include in facets(covered).items():
        chosen=covered[include]
        plus=chosen[:,12]==chosen[:,6]
        minus=chosen[:,13]==chosen[:,6]
        result[name]={'all_positive':np.bincount(chosen[plus,2].astype(int),minlength=4).tolist(),
                      'all_negative':np.bincount(chosen[minus,2].astype(int),minlength=4).tolist(),
                      'non_unanimous':np.bincount(chosen[~(plus|minus),2].astype(int),minlength=4).tolist()}
    return result


def case_categories(data,truth,target,names):
    vertices=data[:,14].astype(int)
    instances=truth[vertices]
    groups={}
    for instance in np.unique(instances):
        if instance<0:
            key='unknown'
        else:
            key='target' if instance==target else names[int(instance)]
        selected=data[instances==instance]
        tested=selected[selected[:,0]>0,5]
        numbers=groups.setdefault(key,dict(disputed=0,covered=0,positive_lseg=0,nonpositive_lseg=0))
        numbers['disputed']+=len(selected)
        numbers['covered']+=len(tested)
        numbers['positive_lseg']+=int((tested>0).sum())
        numbers['nonpositive_lseg']+=int((tested<=0).sum())
    return groups


def run_batch(batch,args,examples):
    anchor_root=Path(f'{batch}-grow')
    projections=Path(f'{batch}-projection')
    ls=Path(f'{batch}-lseg')
    source=json.loads((anchor_root/'manifest.json').read_text())
    group_root=Path(f'{batch}-instance-verified')
    scenes=json.loads((group_root/'manifest.json').read_text())['scenes']
    records=[]
    evaluated={}
    per_frame=[]
    resource={}
    cases={}
    for scene in scenes:
        item=source['scenes'][scene]
        with np.load(anchor_root/f'{scene}_geometry.npz') as g:
            xyz=g['xyz']
        raw=json.loads((group_root/scene/'associations.json').read_text())
        tst,names,_=labels_for_scene(args.mesh,scene,xyz)
        truth=tst['instance']
        match=anchor_truth(scene,item,truth,projections,anchor_root,source['config'])
        acceptable=[]
        for group,nodes in enumerate(raw['groups']['Geometry']):
            collection=collection_for(nodes,item)
            if len(collection)<2:
                continue
            label=match[nodes]
            if (label<0).any() or not np.all(label==label[0]):
                continue
            acceptable.append((group,int(label[0]),collection))
        if not acceptable:
            continue
        frame_ids=item['frames']
        poses=dict(zip(frame_ids,map(int,viewpoint_clusters(scene,frame_ids))))
        views={f:View.load(scene,f,len(xyz),projections,ls,None) for f in frame_ids}
        dims={f:Frame(v.ids,[v.ids[mask] for mask in v.masks],v.ids[owners(v)>=0]) for f,v in views.items()}
        features={f:normalized(v.features-v.features.mean(axis=0)) if len(v.features) else v.features
                  for f,v in views.items()}
        torch.cuda.reset_peak_memory_stats()
        rng=np.random.default_rng(8647+int(scene[5:9]))
        packed=[]
        local=[]
        for group,target,collection in acceptable:
            category=table_or_chair(names[target])
            row,values,views_out=per_group(scene,group,target,collection,dims,views,
                                         features,poses,xyz,truth,names,rng,category)
            records.append(row)
            local.append(row)
            packed.append((category,values))
            per_frame.extend(views_out)
        for name,case in examples.items():
            if case['scene']!=scene:
                continue
            collection={r['frame']:r['masks'] for r in case['masks']}
            row,pts,view_scores=per_group(scene,case['group'],case['target'],collection,dims,views,
                                          features,poses,xyz,truth,names,rng,name)
            cases[name]=dict(scene=scene,group=case['group'],category=case['category'],
                             coverage=row,results=calculate(pts),view_scores=view_scores,
                             by_ground_truth=case_categories(pts,truth,case['target'],names))
        evaluated[scene]=packed
        resource[scene]=dict(peak_mib=torch.cuda.max_memory_allocated()/2**20,
                             retries=sum(row['gpu_retries'] for row in local))
        print(scene,sum(row['disputed'] for row in local),sum(row['pixel_support'] for row in local),flush=True)
    return evaluated,records,per_frame,resource,cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh',type=Path,required=True)
    parser.add_argument('--disagreement',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batches',nargs='+',default=BATCHES)
    args=parser.parse_args()
    truth=json.loads((args.disagreement/'summary.json').read_text())
    args.out.mkdir()
    start=time.monotonic()
    device=dict(name=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                torch=str(torch.__version__),runtime=torch.version.cuda)
    packed={}
    group_stats=[]
    per_frame=[]
    resource={}
    examples={}
    for batch in args.batches:
        arrays,groups,views,cuda,cases=run_batch(batch,args,truth['examples'])
        packed.update(arrays)
        group_stats.extend(dict(batch=batch,**row) for row in groups)
        per_frame.extend(views)
        resource.update(cuda)
        examples.update(cases)
    flattened=[(k,v) for scene in packed.values() for k,v in scene]
    scopes={scope:calculate(np.concatenate([v for name,v in flattened if scope=='all' or scope==name]))
            for scope in ('all','table','chair','other') if any(scope=='all' or scope==k for k,_ in flattened)}
    if set(args.batches)==set(BATCHES):
        assert scopes['all']['points']==truth['cohorts']['all']['co_visible_conflict'],scopes['all']['points']
        assert scopes['all']['explicit_total']==truth['cohorts']['all']['conflict_other_mask']
    arrays={scene:np.concatenate([matrix for _,matrix in rows]) for scene,rows in packed.items() if rows}
    all_data=np.concatenate(list(arrays.values()))
    settings=dict(CONFIG,prototype_separation=CUDA_SCORING['local_prototype_separation'],
                  initial_gpu_batch=CUDA_SCORING['gpu_batch'])
    summary=dict(results=scopes,examples=examples,cuda=resource,settings=settings,device=device,
                 full_cohort_fallback=fallback_metrics(all_data),
                 scene_fallback={scene:fallback_metrics(values) for scene,values in arrays.items()},
                 sign_agreement=consistent_sign(all_data),point_array_columns=COLUMNS,
                 exact_cohort_reproduced=set(args.batches)==set(BATCHES),
                 seconds=time.monotonic()-start)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    for filename,rows in (('groups.csv',group_stats),('view-probes.csv',per_frame)):
        if rows:
            with (args.out/filename).open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    np.savez_compressed(args.out/'scored-points-by-scene.npz',**arrays)


if __name__=='__main__':
    main()
