"""Ablate pixel and region ownership only on 3D points with competing instance votes."""

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from fuse import View, normalized
from instance_expand_graph import viewpoint_clusters
from instance_view_fusion import observations
from local_edge_cut import owners

ARMS=('Geometry','ODISE','LSeg','Fusion','ShuffleODISE','ShuffleLSeg')
CONFIG=dict(geometry_margin=.10, pixel_strength=.15, region_strength=.10,
            stable_score=.75, min_reference_groups=2, neighbors=8, reference_radius_m=.20,
            min_pixel_groups=2, gpu_batch=128, local_prototype_separation=.025)


def member_votes(group,nodes,views,labels):
    per_view=defaultdict(list)
    for node in group:
        per_view[nodes[node].view].append(nodes[node].points)
    points=np.unique(np.concatenate([node for members in per_view.values() for node in members]))
    positive=np.zeros(len(points),np.int16)
    observed=np.zeros(len(points),np.int16)
    support={}
    for frame,members in per_view.items():
        view=views[frame]
        index=view.lookup[points]
        use=np.flatnonzero(index>=0)
        union=np.unique(np.concatenate(members))
        matched=np.isin(points[use],union,assume_unique=True)
        positive[use]+=matched
        observed[use]+=matched|(labels[frame][index[use]]>=0)
        support[frame]=use[matched]
    soft=positive/np.maximum(observed,1)
    rank=(.90*soft+.10*np.minimum(positive/3,1)).astype(np.float32)
    return dict(roi=points,probability=soft,rank=rank,views=observed,support=support)


def rivals(votes, vertices, clusters):
    winner=np.full(vertices,-1,np.int32)
    rival=np.full_like(winner,-1)
    first=np.zeros(vertices,np.float32)
    second=np.zeros_like(first)
    for group,data in enumerate(votes):
        valid=data['probability']>=.5
        ids,score=data['roi'][valid],data['rank'][valid]
        preceding=first[ids].copy()
        better=score>preceding
        improves_second=(~better)&(score>second[ids])
        rival[ids[better]]=winner[ids[better]]
        second[ids[better]]=preceding[better]
        rival[ids[improves_second]]=group
        second[ids[improves_second]]=score[improves_second]
        winner[ids[better]]=group
        first[ids[better]]=score[better]
    gap=first-second
    disputed=np.flatnonzero((rival>=0)&(gap<=CONFIG['geometry_margin']))
    stable=[]
    for group,data in enumerate(votes):
        viewpoints=np.zeros(len(data['roi']),np.uint16)
        for frame,idx in data['support'].items():
            viewpoints[idx]|=np.uint16(1<<int(clusters[frame]))
        multi=np.asarray([int(word).bit_count()>=CONFIG['min_reference_groups'] for word in viewpoints])
        roi=data['roi']
        reliable=(winner[roi]==group)&(first[roi]>=CONFIG['stable_score'])&(gap[roi]>.20)&multi
        stable.append(roi[reliable])
    return winner,rival,first,second,disputed,stable


def cuda_visual_scores(feature,point_ref,neighbor_a,neighbor_b):
    out=np.zeros(len(point_ref),np.float32)
    covered=np.zeros(len(point_ref),bool)
    step=CONFIG['gpu_batch']
    start=retries=0
    while start<len(point_ref):
        stop=min(start+step,len(point_ref))
        interval=slice(start,stop)
        try:
            points=torch.as_tensor(feature[point_ref[interval]],device='cuda')
            vec_a=torch.as_tensor(feature[neighbor_a[interval]],device='cuda')
            vec_b=torch.as_tensor(feature[neighbor_b[interval]],device='cuda')
            f=torch.nn.functional.normalize
            A=f(vec_a.mean(dim=1),dim=-1)
            B=f(vec_b.mean(dim=1),dim=-1)
            gap=(1-(A*B).sum(dim=-1))
            out[interval]=((points*(B-A)).sum(dim=-1)/gap.clamp_min(.07)).clamp(-1,1).cpu().numpy()
            covered[interval]=(gap>=CONFIG['local_prototype_separation']).cpu().numpy()
        except torch.OutOfMemoryError:
            if step<=1:
                raise
            step//=2
            retries+=1
        else:
            start=stop
        finally:
            points=vec_a=vec_b=A=B=gap=None
        if start<stop:
            torch.cuda.empty_cache()
    return out,covered,retries


def pixels_for_pair(xyz,points,views,features,clusters,first,second):
    maximum=int(clusters.max())+1
    scores=np.zeros((maximum,len(points)),np.float32)
    sightings=np.zeros_like(scores,dtype=np.int16)
    k=CONFIG['neighbors']
    retries=0
    for frame,(view,feature) in enumerate(zip(views,features)):
        ids=np.flatnonzero(view.lookup[points]>=0)
        known_a=first[view.lookup[first]>=0]
        known_b=second[view.lookup[second]>=0]
        if not len(ids) or min(len(known_a),len(known_b))<k:
            continue
        ok=np.ones(len(ids),bool)
        nearest=[]
        for anchors in (known_a,known_b):
            dist,near=cKDTree(xyz[anchors]).query(xyz[points[ids]],k=k)
            ok&=dist[:,-1]<=CONFIG['reference_radius_m']
            nearest.append(view.lookup[anchors[near]])
        ids=ids[ok]
        if not len(ids):
            continue
        out,valid,rescales=cuda_visual_scores(feature,view.lookup[points[ids]],
                                             nearest[0][ok],nearest[1][ok])
        retries+=rescales
        camera=clusters[frame]
        scores[camera,ids[valid]]+=out[valid]
        sightings[camera,ids[valid]]+=1
    diversity=(sightings>0).sum(axis=0)
    values=(scores/np.maximum(sightings,1)).sum(axis=0)/np.maximum(diversity,1)
    valid=diversity>=CONFIG['min_pixel_groups']
    return np.where(valid,values,0.),valid,retries


def own_regions(points,group,nodes,views,other):
    scores=np.zeros(len(points),np.float32)
    hits=np.zeros(len(points),np.int16)
    same=defaultdict(list)
    rival=defaultdict(list)
    for i in group:
        node=nodes[i]
        same[node.view].append(views[node.view].embeddings[node.query])
    for i in other:
        node=nodes[i]
        rival[node.view].append(views[node.view].embeddings[node.query])
    for frame in same:
        target=[e for v,raw in same.items() if v!=frame for e in raw]
        outside=[e for v,raw in rival.items() if v!=frame for e in raw]
        if not target or not outside:
            continue
        focus,background=(normalized(np.mean(p,axis=0)) for p in (target,outside))
        scale=max(1-float(focus@background),.08)
        term=np.full(len(points),-np.inf,np.float32)
        for j in group:
            node=nodes[j]
            if node.view!=frame:
                continue
            claimed=np.isin(points,node.points,assume_unique=True)
            e=views[node.view].embeddings[node.query]
            evidence=np.clip(((focus-background)@e)/scale,-1,1)
            term[claimed]=np.maximum(term[claimed],evidence)
        seen=np.isfinite(term)
        scores[seen]+=term[seen]
        hits[seen]+=1
    return scores/np.maximum(hits,1),hits


def run_scene(scene,item,args,rng):
    path=args.anchors/f'{scene}_geometry.npz'
    (args.out/path.name).symlink_to(path.resolve())
    with np.load(path) as g:
        xyz=g['xyz']
    relation=json.loads((args.base/scene/'associations.json').read_text())
    nodes=observations(item,scene,args.anchors,xyz)
    assert relation['observations']==[node.key for node in nodes]
    groups=relation['groups']['Geometry']
    frames=item['frames']
    pose=viewpoint_clusters(scene,frames)
    views=[View.load(scene,f,len(xyz),args.projections,args.lseg,None) for f in frames]
    features=[normalized(v.features-v.features.mean(axis=0)) if len(v.features) else v.features
              for v in views]
    colors=[owners(v) for v in views]
    votes=[member_votes(g,nodes,views,colors) for g in groups]
    winner,rival,score_first,score_second,editable,stable=rivals(votes,len(xyz),pose)
    labels={}
    for idx,s in enumerate(votes):
        baseline=args.base/scene/'Geometry'/f'{idx}.npz'
        with np.load(baseline) as d:
            if not (np.array_equal(s['roi'],d['roi']) and np.array_equal(winner[d['roi']]==idx,d['hard'])):
                raise RuntimeError(f'Cannot reproduce the fixed geometric reference for {scene}/{idx}')

    torch.cuda.reset_peak_memory_stats()
    pixels=np.zeros(len(editable),np.float32)
    native=pixels.copy()
    pixel_valid=np.zeros(len(editable),bool)
    odise_valid=pixel_valid.copy()
    blocks=defaultdict(list)
    for offset,p in enumerate(editable):
        blocks[int(winner[p]),int(rival[p])].append(offset)
    retries=0
    for (a,b),items in blocks.items():
        local=editable[items]
        p,valid,extra=pixels_for_pair(xyz,local,views,features,pose,stable[a],stable[b])
        retries+=extra
        sa,na=own_regions(local,groups[a],nodes,views,groups[b])
        sb,nb=own_regions(local,groups[b],nodes,views,groups[a])
        template=(na>0)&(nb>0)
        pixels[items],pixel_valid[items]=p,valid
        native[items],odise_valid[items]=np.where(template,(sb-sa)/2,0),template
    shuffle_p=pixels.copy()
    shuffle_o=native.copy()
    for key,items in blocks.items():
        ids=np.asarray(items)
        pp,oo=ids[pixel_valid[ids]],ids[odise_valid[ids]]
        shuffle_p[pp]=rng.permutation(pixels[pp])
        shuffle_o[oo]=rng.permutation(native[oo])
    geom=score_second[editable]-score_first[editable]
    p=CONFIG['pixel_strength']*pixels
    o=CONFIG['region_strength']*native
    scores=dict(Geometry=geom,ODISE=geom+o,LSeg=geom+p,Fusion=geom+p+o,
                ShuffleODISE=geom+p+CONFIG['region_strength']*shuffle_o,
                ShuffleLSeg=geom+o+CONFIG['pixel_strength']*shuffle_p)
    scene_out=args.out/scene
    scene_out.mkdir()
    flips={}
    for arm,decision in scores.items():
        flipped=decision>0
        flips[arm]=flipped
        assignment=winner.copy()
        assignment[editable[flipped]]=rival[editable[flipped]]
        dest=scene_out/arm
        dest.mkdir()
        is_disputed=np.zeros(len(xyz),bool)
        is_disputed[editable]=True
        for i,observation in enumerate(votes):
            roi=observation['roi']
            hard=assignment[roi]==i
            soft=observation['probability'].astype(np.float32)
            soft[hard]=np.maximum(soft[hard],.5)
            soft[~hard]=np.minimum(soft[~hard],np.nextafter(np.float32(.5),np.float32(0)))
            np.savez_compressed(dest/f'{i}.npz',roi=roi,hard=hard,soft=soft,
                                views=observation['views'],uncertain=is_disputed[roi])
    relation['groups']={arm:groups for arm in ARMS}
    (scene_out/'associations.json').write_text(json.dumps(relation))
    np.savez_compressed(scene_out/'disputed.npz',point=editable,a=winner[editable],b=rival[editable],
                        pixel_valid=pixel_valid,odise_valid=odise_valid,
                        pixel_evidence=pixels,region_evidence=native,**flips)
    return dict(disputed=len(editable),pixel_eligible=int(pixel_valid.sum()),odise_eligible=int(odise_valid.sum()),
                changed={g:int(flips[g].sum()) for g in ARMS},
                peak=torch.cuda.max_memory_allocated()/2**20,retries=retries)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('base','anchors','projections','lseg','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--scene',action='append')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is needed to score local visual evidence')
    manifest=json.loads((args.base/'manifest.json').read_text())
    source=json.loads((args.anchors/'manifest.json').read_text())['scenes']
    scenes=args.scene or manifest['scenes']
    args.out.mkdir()
    before=time.monotonic()
    log={}
    for scene in scenes:
        log[scene]=run_scene(scene,source[scene],args,np.random.default_rng(417719+int(scene[5:9])))
        print(scene,log[scene],flush=True)
    manifest.update(scenes=scenes,groups=ARMS,disputed_settings=CONFIG,
                    mode='Dual visual ownership on disputed points with fixed 3D groups',
                    uses_text=False,cuda=torch.cuda.get_device_name(),
                    compute_capability=torch.cuda.get_device_capability())
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'diagnostics.json').write_text(json.dumps(dict(scenes=log,seconds=time.monotonic()-before)))


if __name__=='__main__':
    main()
