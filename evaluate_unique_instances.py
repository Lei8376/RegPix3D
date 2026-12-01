"""Evaluate grouping, fragmentation and one-to-one 3D masks on fixed ScanNet labels."""

import argparse
from collections import Counter
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import boundary_metrics, labels_for_scene, match_anchor
from instance_view_fusion import ARMS


def ratio(a,b):
    return float(a/b) if b else None


def pairing(tp,positive,predicted):
    return dict(true_positive=int(tp),possible=int(positive),predicted=int(predicted),
                precision=ratio(tp,predicted),recall=ratio(tp,positive),
                f1=ratio(2*tp,predicted+positive))


def anchor_truth(scene, manifest, geom, projection, anchors, match_config):
    frames={}
    for frame in manifest['frames']:
        with np.load(projection/f'{scene}_{frame}_projection.npz') as d:
            frames[frame]=d['vertex_id']
    reference=[]
    for node in manifest['candidates']:
        with np.load(anchors/scene/f"{node['candidate']}.npz") as d:
            anchor=d['anchor']
        gt,_,_=match_anchor(anchor,frames[node['anchor_frame']],geom,match_config)
        reference.append(-1 if gt is None else gt)
    return np.array(reference)


def cluster_quality(partition, truth, frames):
    known=truth>=0
    a,b=np.triu_indices(len(truth),k=1)
    select=known[a]&known[b]&(frames[a]!=frames[b])
    a,b=a[select],b[select]
    true=truth[a]==truth[b]
    belonging=np.full(len(truth),-1,np.int32)
    representative=[]
    mixed=0
    splits=Counter()
    for i,cluster in enumerate(partition):
        belonging[cluster]=i
        votes=Counter(truth[cluster][known[cluster]].tolist())
        representative.append(votes.most_common(1)[0][0] if votes else -1)
        mixed+=len(votes)>1
        splits.update(votes.keys())
    if np.any(belonging<0):
        raise ValueError('Incomplete partition')
    joins=belonging[a]==belonging[b]
    value=pairing((joins&true).sum(),true.sum(),joins.sum())
    value.update(mixed_clusters=mixed,gt_instances_touched=len(splits),
                 gt_instances_fragmented=sum(z>1 for z in splits.values()),
                 excess_fragments=sum(z-1 for z in splits.values()),
                 single_view_clusters=sum(len(cluster)==1 for cluster in partition))
    return value, belonging, representative


def boundaries(labels, edges):
    cross=edges[labels[edges[:,0]]!=labels[edges[:,1]]]
    values=labels[cross].ravel()
    vertices=np.repeat(cross,2,axis=0)
    keep=values>=0
    labels,vertices=values[keep],vertices[keep]
    if not len(labels):
        return {}
    order=np.argsort(labels,kind='stable')
    index=np.r_[0,np.flatnonzero(np.diff(labels[order]))+1,len(order)]
    return {int(labels[order[a]]):np.unique(vertices[order[a:b]].reshape(-1))
            for a,b in zip(index[:-1],index[1:])}


def unique_mask_quality(ids, points, annotated, truth, valid_edges, gt_boundary, xyz, tolerance, minimum,
                        eligible_gt=None):
    nonempty=0
    for i,mask in enumerate(points):
        if (ids[mask]>=0).any():
            raise RuntimeError('Two final instances still claim a vertex')
        ids[mask]=i
        nonempty+=bool(len(mask))
    got=np.flatnonzero(np.bincount(truth[annotated])>=minimum)
    if eligible_gt is not None:
        got=got[np.isin(got,eligible_gt)]
    gt_code=np.full(int(truth[annotated].max())+1,-1,np.int32)
    gt_code[got]=np.arange(len(got))
    pairing_ids=ids[annotated]
    gt_labels=gt_code[truth[annotated]]
    valid=(pairing_ids>=0)&(gt_labels>=0)
    counts=np.bincount(gt_labels[gt_labels>=0],minlength=len(got))
    predictions=np.bincount(pairing_ids[pairing_ids>=0],minlength=len(points))
    truth_hits=np.bincount((pairing_ids[valid]*len(got)+gt_labels[valid]),
                           minlength=len(points)*len(got)).reshape(len(points),len(got))
    iou=truth_hits/np.maximum(predictions[:,None]+counts[None,:]-truth_hits,1)
    pred_boundary=boundaries(ids,valid_edges)
    result=dict(pred_masks=nonempty,empty_masks=len(points)-nonempty,gt_instances=len(got),
                best_iou_sum=float(iou.max(axis=0,initial=0).sum()))
    retrieved=[]
    for threshold in (.25,.50):
        num=int(round(100*threshold))
        viable=iou>=threshold
        ii,jj=linear_sum_assignment(-((min(iou.shape)+1)*viable+iou))
        keep=viable[ii,jj]
        ii,jj=ii[keep],jj[keep]
        result[f'matched_{num}']=len(ii)
        if num==50:
            result['iou_sum']=float(iou[ii,jj].sum())
            f1=[]
            empty=np.empty(0,np.int32)
            for p,g in zip(ii,jj):
                gt=int(got[g])
                metrics=boundary_metrics(pred_boundary.get(int(p),empty),gt_boundary.get(gt,empty),xyz,tolerance)
                if metrics[0] is not None:
                    f1.append(metrics[0])
                retrieved.append(dict(pred_id=int(p),gt_id=gt,iou=float(iou[p,g]),
                                      boundary_f1=metrics[0]))
            result['boundary_sum']=float(sum(f1))
            result['boundary_measured']=len(f1)
    return result,retrieved


def totals(items):
    summed=Counter()
    for item in items:
        summed.update({k:v for k,v in item.items() if k not in ('precision','recall','f1')})
    rate=pairing(summed['true_positive'],summed['possible'],summed['predicted'])
    rate.update({k:v for k,v in summed.items() if k not in rate})
    rate.update(precision25=ratio(summed['matched_25'],summed['pred_masks']),
                recall25=ratio(summed['matched_25'],summed['gt_instances']),
                precision50=ratio(summed['matched_50'],summed['pred_masks']),
                recall50=ratio(summed['matched_50'],summed['gt_instances']),
                boundary50=ratio(summed['boundary_sum'],summed['boundary_measured']),
                matched_iou50=ratio(summed['iou_sum'],summed['matched_50']),
                average_best_iou=ratio(summed['best_iou_sum'],summed['gt_instances']))
    return rate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('fused','anchors','projections','mesh','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.fused/'manifest.json').read_text())
    source=json.loads((args.anchors/'manifest.json').read_text())['scenes']
    args.out.mkdir()
    config=manifest['evaluation_config']
    settings=manifest['settings']
    scenes={}
    pair_rows=[]
    for scene in manifest['scenes']:
        current=args.fused/scene
        relation=json.loads((current/'associations.json').read_text())
        with np.load(args.fused/f'{scene}_geometry.npz') as df:
            xyz,edges,vis=df['xyz'],df['edges'],df['visibility']
        tracks,names,_=labels_for_scene(args.mesh,scene,xyz)
        truth=tracks['instance']
        assigned=anchor_truth(scene,source[scene],truth,args.projections,args.anchors,config)
        nodes=source[scene]['candidates']
        assert [r['candidate'] for r in nodes]==relation['observations']
        frames=np.array([r['anchor_frame'] for r in nodes])
        annotated=(truth>=0)&(vis>0)
        valid_edges=edges[annotated[edges].all(axis=1)]
        gt_boundary=boundaries(truth,valid_edges)
        arms={}
        associations={}
        matched={}
        for arm in ARMS:
            partition=relation['groups'][arm]
            cluster,groups,rep=cluster_quality(partition,assigned,frames)
            points=[]
            for index in range(len(partition)):
                with np.load(current/arm/f'{index}.npz') as mask:
                    hard=mask['hard']
                    assert np.array_equal(hard,mask['soft']>=.5)
                    points.append(mask['roi'][hard])
            shape,retrieved=unique_mask_quality(np.full(len(xyz),-1,np.int32),points,annotated,
                    truth,valid_edges,gt_boundary,xyz,config['boundary_tolerance_m'],
                    settings['instance_truth_min_vertices'])
            arms[arm]={**cluster,**shape}
            associations[arm]=groups
            matched[arm]=retrieved
        counts=Counter()
        for pair in relation['pairs']:
            a,b=pair['a'],pair['b']
            if assigned[a]<0 or assigned[b]<0:
                continue
            same=bool(assigned[a]==assigned[b])
            counts['considered_matched_pairs']+=1
            counts['positive_matched_pairs']+=same
            counts['eligible_positive']+=same and pair['link']
            merged={g:bool(v[a]==v[b]) for g,v in associations.items()}
            pair_rows.append(dict(scene=scene,observation_a=nodes[a]['candidate'],
                                  observation_b=nodes[b]['candidate'],same_gt=same,
                                  label_a=names.get(assigned[a]),label_b=names.get(assigned[b]),
                                  iou=pair['direct'],witness=pair['witness'],legal=pair['link'],
                                  native=pair['native'],pixel=pair['pixel'],pixel_views=pair['pixel_views'],
                                  **{f'merged_{g}':m for g,m in merged.items()}))
        scenes[scene]=dict(arms=arms,matched=matched,pair_pool=dict(counts),
                           observations=len(nodes),known_observations=int((assigned>=0).sum()))
    pooled={arm:totals([s['arms'][arm] for s in scenes.values()]) for arm in ARMS}
    if pair_rows:
        with (args.out/'view-pairs.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(pair_rows[0]))
            writer.writeheader()
            writer.writerows(pair_rows)
    (args.out/'summary.json').write_text(json.dumps(dict(scenes=scenes,pooled=pooled),indent=2))
    for arm,record in pooled.items():
        print(arm,{k:record[k] for k in ('pred_masks','precision','recall','recall50','precision50')},flush=True)


if __name__=='__main__':
    main()
