"""Associate 2D mask observations globally and emit one soft 3D mask per component."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
import torch

from fuse import View
from local_edge_cut import owners

ARMS = ('Geometry','ODISE','LSeg','Fusion','ShuffleODISE','ShuffleLSeg')
CONFIG = dict(close_m=.14, shared_min=12, witness_min=.24, edge_threshold=.51,
              semantic_weight=.20, pixel_samples=64, pixel_min=12, pixel_batch=64,
              duplicate_tau=.70, instance_truth_min_vertices=40, foreground_threshold=.50)


@dataclass
class Observation:
    key: str
    view: int
    query: int
    points: np.ndarray
    sample: np.ndarray
    low: np.ndarray
    high: np.ndarray


def sample_ids(ids, maximum):
    if len(ids) > maximum:
        return ids[np.linspace(0,len(ids)-1,maximum,dtype=int)]
    return ids


def observations(item,scene,base,xyz):
    nodes=[]
    frames=item['frames']
    for row in item['candidates']:
        key=row['candidate']
        with np.load(base/scene/f'{key}.npz') as data:
            ids=data['anchor']
        if len(ids)<CONFIG['instance_truth_min_vertices']:
            raise ValueError(f'Unexpected empty or small anchor {scene}/{key}')
        xyz_on=xyz[ids]
        nodes.append(Observation(key,frames.index(row['anchor_frame']),row['anchor_query'],
                                 ids,sample_ids(ids,2048),xyz_on.min(axis=0),xyz_on.max(axis=0)))
    return nodes


def view_histograms(nodes,views,labels):
    max_masks=max((len(view.masks) for view in views),default=0)
    counts=np.zeros((len(nodes),len(views),max(1,max_masks)),np.float32)
    known=np.zeros((len(nodes),len(views)),np.int32)
    if not nodes:
        return counts,known
    sample=np.concatenate([node.sample for node in nodes])
    node_index=np.repeat(np.arange(len(nodes)),[len(node.sample) for node in nodes])
    for j,(view,visible_owner) in enumerate(zip(views,labels)):
        owners_by_vertex=np.full(len(view.lookup),-1,np.int32)
        owners_by_vertex[view.ids]=visible_owner
        assigned=owners_by_vertex[sample]
        assigned_here=assigned>=0
        width=len(view.masks)
        if not width or not assigned_here.any():
            continue
        bins=node_index[assigned_here]*width+assigned[assigned_here]
        grouped=np.bincount(bins,minlength=len(nodes)*width).reshape(len(nodes),width)
        totals=grouped.sum(axis=1)
        known[:,j]=totals
        counts[:,j,:width]=grouped/np.maximum(totals[:,None],1)
    return counts,known


def pair_geometry(nodes,views,hist,visible):
    records=[]
    camera=np.asarray([node.view for node in nodes])
    conflict=camera[:,None]==camera[None,:]
    if len(nodes)<2:
        return records,conflict
    minimum=CONFIG['shared_min']
    low=np.stack([node.low for node in nodes])
    high=np.stack([node.high for node in nodes])
    observed=np.full((len(nodes),len(views)),-1,np.int32)
    has_support=visible>=minimum
    dominant=hist.argmax(axis=-1)
    strong=hist.max(axis=-1)>=.65

    overlap=None
    if len(nodes)<=5000:
        vertices=np.concatenate([node.points for node in nodes])
        row=np.repeat(np.arange(len(nodes)),[len(node.points) for node in nodes])
        membership=csr_matrix((np.ones(len(vertices),np.int32),(row,vertices)),
                              shape=(len(nodes),len(views[0].lookup)))
        overlap=(membership@membership.T).toarray()

    close=CONFIG['close_m']
    margin=np.finfo(low.dtype).eps * (1+close)
    for a,p in enumerate(nodes[:-1]):
        delta=np.maximum(np.maximum(low[a]-high[a+1:],low[a+1:]-high[a]),0)
        distance=np.linalg.norm(delta,axis=1)
        scan=np.flatnonzero((distance<=close+margin)&(camera[a+1:]!=p.view))
        for offset in scan:
            if distance[offset]>=close-margin and np.linalg.norm(delta[offset])>close:
                continue
            b=a+1+int(offset)
            q=nodes[b]
            hits=int(overlap[a,b]) if overlap is not None else len(
                np.intersect1d(p.points,q.points,assume_unique=True))
            direct=0.
            if hits>=minimum:
                if observed[a,q.view]<0:
                    observed[a,q.view]=np.count_nonzero(views[q.view].lookup[p.points]>=0)
                if observed[b,p.view]<0:
                    observed[b,p.view]=np.count_nonzero(views[p.view].lookup[q.points]>=0)
                direct=hits/max(int(observed[a,q.view]+observed[b,p.view])-hits,1)
            matching=has_support[a]&has_support[b]
            matching[[p.view,q.view]]=False
            evidence=np.minimum(hist[a,matching],hist[b,matching]).max(axis=1)
            consensus=np.sort(evidence)[-2:]
            witness=(.70*float(consensus[-1])+.30*float(consensus[-2])
                     if len(consensus)>=2 else .75*float(consensus[0]) if len(consensus) else 0.)
            distinct=np.count_nonzero(matching&strong[a]&strong[b]&(dominant[a]!=dominant[b]))
            shared=np.count_nonzero(matching)
            incompatible=(distinct>=2 and distinct>=.60*shared and direct<.10 and witness<.35)
            conflict[a,b]=conflict[b,a]=incompatible
            link=(hits>=minimum or witness>=CONFIG['witness_min']) and not incompatible
            control=(direct>=.70 and hits>=32) or incompatible
            if not (link or control):
                continue
            score=max(.88*direct+.12*witness,.72*witness+.25*direct)
            records.append(dict(a=a,b=b,direct=direct,witness=witness,geometry=score,
                                overlap=hits,views=shared,distinct=distinct,
                                link=bool(link),negative=bool(incompatible)))
    return records,conflict


def without_overlap(sample,reference):
    indices=np.searchsorted(reference,sample)
    match=(indices<len(reference)) & (reference[np.minimum(indices,len(reference)-1)]==sample)
    return sample[~match]


def cuda_means(bank, indices, step):
    count=len(indices)
    result=np.empty(count,np.float32)
    tries=0
    start=0
    while start<count:
        stop=min(start+step,count)
        block=indices[start:stop]
        converted=np.maximum(block,0)
        try:
            valid=torch.as_tensor(block>=0,device='cuda')
            feature=(torch.as_tensor(bank[converted],device='cuda') if isinstance(bank,np.ndarray)
                     else bank[torch.as_tensor(converted,device='cuda')])
            average=torch.nn.functional.normalize((feature*valid[...,None]).sum(dim=2),dim=-1)
            result[start:stop]=(average[:,0]*average[:,1]).sum(dim=-1).cpu().numpy()
        except torch.OutOfMemoryError:
            if step<=1:
                raise
            step//=2
            tries+=1
        else:
            start=stop
        finally:
            feature=None
            valid=None
        if start<stop:
            torch.cuda.empty_cache()
    return result,tries


def pixel_evidence(nodes,views,records):
    channels=[(without_overlap(nodes[r['a']].sample,nodes[r['b']].points),
               without_overlap(nodes[r['b']].sample,nodes[r['a']].points)) for r in records]
    evidence=np.zeros(len(records),np.float32)
    tally=np.zeros(len(records),np.int16)
    retries=0
    if not records:
        return evidence,tally,retries
    left,right=np.array([(r['a'],r['b']) for r in records]).T
    source_views=np.array([n.view for n in nodes])
    node_samples=np.concatenate([n.sample for n in nodes])
    offsets=np.cumsum([0,*[len(n.sample) for n in nodes]])[:-1]
    cap=CONFIG['pixel_samples']
    for j,view in enumerate(views):
        if not len(view.ids):
            continue
        tasks=[]
        ids=[]
        seen=np.add.reduceat(view.lookup[node_samples]>=0,offsets)
        allowed=(seen>=CONFIG['pixel_min'])&(source_views!=j)
        for i in np.flatnonzero(allowed[left]&allowed[right]):
            u,v=channels[i]
            rows=[view.lookup[u],view.lookup[v]]
            samples=[sample_ids(x[x>=0],cap) for x in rows]
            if min(map(len,samples))<CONFIG['pixel_min']:
                continue
            tasks.append([np.pad(x,(0,cap-len(x)),constant_values=-1) for x in samples])
            ids.append(i)
        if not tasks:
            continue
        try:
            bank=torch.as_tensor(view.features,device='cuda')
        except torch.OutOfMemoryError:
            bank=view.features
            retries+=1
        if isinstance(bank,np.ndarray):
            torch.cuda.empty_cache()
        scores,attempts=cuda_means(bank,np.asarray(tasks),CONFIG['pixel_batch'])
        evidence[ids]+=scores
        tally[ids]+=1
        retries+=attempts
        del bank
    return evidence/np.maximum(tally,1),tally,retries


def calibrate(records, values, observed, center, scale):
    good=np.asarray([r['direct']>=.70 and r['overlap']>=32 for r in records],dtype=bool)&observed
    bad=np.asarray([r['negative'] for r in records],dtype=bool)&observed
    if min(good.sum(),bad.sum())>=12:
        hi,lo=np.median(values[good]),np.median(values[bad])
        if hi>lo:
            center=float(.5*(hi+lo))
            scale=max(float(.5*(hi-lo)),scale*.6)
    return np.where(observed,np.clip((values-center)/scale,-1,1),0),dict(
        center=center,scale=scale,positives=int(good.sum()),negatives=int(bad.sum()))


def shuffled(values, geometry, available, rng):
    reshuffled=values.copy()
    bins=np.minimum((geometry*8).astype(int),7)
    for index in range(8):
        ids=np.flatnonzero((bins==index)&available)
        reshuffled[ids]=rng.permutation(values[ids])
    return reshuffled


def merge_components(count,links,scores,records,incompatible):
    # One observation per view in each component, with incompatibilities checked across all members.
    leader=np.arange(count)
    pockets=[[i] for i in range(count)]
    order=np.argsort(-scores,kind='stable')
    rejected=0
    for index in order:
        if not links[index] or scores[index]<CONFIG['edge_threshold']:
            continue
        left,right=leader[[records[index]['a'],records[index]['b']]]
        if left==right:
            continue
        p,q=pockets[left],pockets[right]
        if incompatible[np.ix_(p,q)].any():
            rejected+=1
            continue
        if len(p)<len(q):
            left,right,p,q=right,left,q,p
        leader[q]=left
        p.extend(q)
        pockets[right]=[]
    return [sorted(ids) for ids in pockets if ids],rejected


def merge_masks(groups,nodes,views,labels,num_vertices):
    masks=[]
    top=np.zeros(num_vertices,np.float32)
    runner_up=np.zeros(num_vertices,np.float32)
    winner=np.full(num_vertices,-1,np.int32)
    for index,group in enumerate(groups):
        members=[nodes[i] for i in group]
        points=np.unique(np.concatenate([node.points for node in members]))
        positive=np.zeros(len(points),np.int16)
        visible=positive.copy()
        for node in members:
            lookup=views[node.view].lookup[points]
            ids=np.flatnonzero(lookup>=0)
            owner=labels[node.view][lookup[ids]]
            yes=np.isin(points[ids],node.points,assume_unique=True)
            positive[ids]+=yes
            visible[ids]+=yes|(owner>=0)
        probability=positive/np.maximum(visible,1)
        rank=(.90*probability+.10*np.minimum(positive/3,1)).astype(np.float32)
        eligible=probability>=CONFIG['foreground_threshold']
        ids=points[eligible]
        ranks=rank[eligible]
        beats=ranks>top[ids]
        runner_up[ids]=np.where(beats,top[ids],np.maximum(runner_up[ids],ranks))
        top[ids[beats]]=ranks[beats]
        winner[ids[beats]]=index
        masks.append((points,probability.astype(np.float32),visible))
    results=[]
    for index,(roi,score,n) in enumerate(masks):
        hard=winner[roi]==index
        overlap=runner_up[roi]>0
        uncertain=overlap & ((top[roi]-runner_up[roi])<.075)
        # The stored decision stays consistent with the competitive instance assignment.
        soft=score.copy()
        soft[~hard]=np.minimum(soft[~hard],np.nextafter(np.float32(.5),np.float32(0)))
        results.append(dict(roi=roi,soft=soft,hard=hard,views=n,uncertain=uncertain))
    return results


def run_scene(scene,item,args,rng):
    geometry=args.base/f'{scene}_geometry.npz'
    (args.out/geometry.name).symlink_to(geometry.resolve())
    with np.load(geometry) as data:
        xyz=data['xyz']
    nodes=observations(item,scene,args.base,xyz)
    views=[View.load(scene,f,len(xyz),args.projections,args.lseg,None) for f in item['frames']]
    labels=[owners(v) for v in views]
    hist,visible=view_histograms(nodes,views,labels)
    records,conflict=pair_geometry(nodes,views,hist,visible)
    geometry_score=np.array([r['geometry'] for r in records],dtype=float)
    links=np.array([r['link'] for r in records],dtype=bool)
    embedding=np.array([views[n.view].embeddings[n.query] for n in nodes])
    ends=np.array([(r['a'],r['b']) for r in records],dtype=int).reshape(-1,2)
    native=((embedding[ends[:,0]]*embedding[ends[:,1]]).sum(axis=1)
            if records else np.empty(0,np.float32))
    torch.cuda.reset_peak_memory_stats()
    before=time.monotonic()
    dense,count,retries=pixel_evidence(nodes,views,records)
    gpu_time=time.monotonic()-before
    gpu_peak=torch.cuda.max_memory_allocated()/2**20
    visual=count>=2
    o,oreg=calibrate(records,native,np.ones(len(records),bool),.70,.18)
    l,lreg=calibrate(records,dense,visual,.88,.10)
    fake_o=shuffled(o,geometry_score,np.ones(len(records),bool),rng)
    fake_l=shuffled(l,geometry_score,visual,rng)
    influence=CONFIG['semantic_weight']*np.clip(1-geometry_score,.2,.8)
    scores={
        'Geometry':geometry_score,'ODISE':geometry_score+influence*o,
        'LSeg':geometry_score+influence*l,'Fusion':geometry_score+influence*(o+l),
        'ShuffleODISE':geometry_score+influence*(fake_o+l),
        'ShuffleLSeg':geometry_score+influence*(o+fake_l),
    }
    folder=args.out/scene
    folder.mkdir()
    clusters={}
    rejected={}
    for arm in ARMS:
        group,reject=merge_components(len(nodes),links,scores[arm],records,conflict)
        masks=merge_masks(group,nodes,views,labels,len(xyz))
        arm_dir=folder/arm
        arm_dir.mkdir()
        for index,payload in enumerate(masks):
            np.savez_compressed(arm_dir/f'{index}.npz',**payload)
        clusters[arm]=group
        rejected[arm]=reject
    for i,pair in enumerate(records):
        pair.update(native=float(native[i]),pixel=float(dense[i]),pixel_views=int(count[i]),
                    confidence={g:float(v[i]) for g,v in scores.items()})
    (folder/'associations.json').write_text(json.dumps(dict(
        observations=[n.key for n in nodes],groups=clusters,pairs=records,rejections=rejected)))
    return dict(nodes=len(nodes),links=int(links.sum()),pixel_links=int((visual&links).sum()),
                geometry_conflicts=int(np.triu(conflict,k=1).sum()),groups={g:len(v) for g,v in clusters.items()},
                native_calibration=oreg,pixel_calibration=lreg,gpu_stage_seconds=gpu_time,
                gpu_peak_mib=gpu_peak,oom_retries=retries)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','projections','lseg','out'):
        parser.add_argument(f'--{arg}',type=Path,required=True)
    parser.add_argument('--scene',action='append')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is required for pooled LSeg visual evidence')
    old=json.loads((args.base/'manifest.json').read_text())
    items=old['scenes']
    if args.scene:
        items={s:items[s] for s in args.scene}
    args.out.mkdir()
    diag={}
    start=time.monotonic()
    for scene,item in items.items():
        rng=np.random.default_rng(68111+int(scene[5:9]))
        diag[scene]=run_scene(scene,item,args,rng)
        print(scene,diag[scene]['links'],diag[scene]['groups'],flush=True)
    index=dict(mode='Global cross-view association and one soft mask per component',settings=CONFIG,
               evaluation_config=old['config'],scenes=list(items),groups=ARMS,
               category_evidence=False,device=torch.cuda.get_device_name(),
               compute_capability=torch.cuda.get_device_capability())
    (args.out/'manifest.json').write_text(json.dumps(index,indent=2))
    (args.out/'diagnostics.json').write_text(json.dumps(dict(scenes=diag,seconds=time.monotonic()-start),indent=2))


if __name__=='__main__':
    main()
