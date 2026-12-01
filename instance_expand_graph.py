"""Add independently witnessed same-view fragments and weak-overlap cross-view associations."""

import argparse
from collections import Counter
from dataclasses import replace
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import torch

from crossfit_layout import camera_folds
from fuse import View, normalized
from instance_view_fusion import (
    ARMS, calibrate, merge_components, merge_masks, observations, pixel_evidence, sample_ids,
    shuffled, view_histograms,
)
from local_edge_cut import owners

CONFIG = dict(max_gap_m=.23, contact_m=.055, observations_min=12, contact_sample=256,
              same_witness=.48, cross_witness=.14, same_contact=.015, cross_contact=.025,
              semantic_weight=.20)
COVISIBLE_CONFIG = dict(min_source_coverage=.58, max_same_view_split_groups=0,
                        cross_contact_distance_m=.09, min_cross_contact=.015)
MESH_CONFIG = dict(short_edge_m=.047, hops=3, min_contact_points=12, min_contact_fraction=.018)


def viewpoint_clusters(scene, frames):
    ids=np.full(len(frames),-1,np.int32)
    for index,(_,verifying) in enumerate(camera_folds(scene,frames)):
        ids[verifying]=index
    return ids


def witness_by_cluster(a,b,nodes,hist,visible,cluster,views=None,require_source_coverage=False):
    n1,n2=nodes[a],nodes[b]
    joint=(visible[a]>=CONFIG['observations_min']) & (visible[b]>=CONFIG['observations_min'])
    joint[[n1.view,n2.view]]=False
    rows=np.flatnonzero(joint)
    if not len(rows):
        return np.empty(0),0
    left,right=hist[a,rows],hist[b,rows]
    intersection=np.minimum(left,right)
    combined=intersection.max(axis=1)
    if require_source_coverage:
        source=views[n1.view]
        union=np.union1d(n1.points,n2.points)
        winner=intersection.argmax(axis=1)
        for j,(view_id,query) in enumerate(zip(rows,winner)):
            if combined[j]<CONFIG['same_witness']:
                continue
            evidence=views[view_id]
            projected=evidence.ids[evidence.masks[query]]
            common=projected[source.lookup[projected]>=0]
            overlap=np.isin(common,union,assume_unique=True).sum()
            if (len(common)<CONFIG['observations_min'] or
                    overlap< COVISIBLE_CONFIG['min_source_coverage']*len(common)):
                combined[j]=0.
    split=(left.max(axis=1)>=.65)&(right.max(axis=1)>=.65)&(left.argmax(axis=1)!=right.argmax(axis=1))
    votes=[]
    negative=0
    group=cluster[rows]
    for camera in np.unique(group):
        subset=group==camera
        strength=float(combined[subset].max())
        votes.append(strength)
        negative+=bool(split[subset].any() and strength<.34)
    return np.sort(votes),negative


def contact_fraction(first,second,p,q,threshold):
    da=p.query(second,k=1)[0]
    db=q.query(first,k=1)[0]
    return min(float((da<=threshold).mean()),float((db<=threshold).mean()))


def nearby_pairs(nodes, maximum):
    low=np.array([n.low for n in nodes])
    high=np.array([n.high for n in nodes])
    for a in range(len(nodes)-1):
        gap=np.maximum(np.maximum(low[a]-high[a+1:],low[a+1:]-high[a]),0)
        for b in np.flatnonzero(np.linalg.norm(gap,axis=1)<=maximum):
            yield a,a+1+int(b)


def new_pairs(nodes, xyz, hist, visible, cluster, legacy, views=None, verify_covisible=False, *, use_all_points=False):
    points=[xyz[n.points if use_all_points else sample_ids(n.points,CONFIG['contact_sample'])] for n in nodes]
    trees=[cKDTree(x) for x in points]
    existing={(r['a'],r['b']):r for r in legacy}
    proposed=[]
    cameras=np.array([n.view for n in nodes])
    conflict=cameras[:,None]==cameras[None,:]
    for (a,b),old in existing.items():
        conflict[a,b]=conflict[b,a]=old['negative']
    for a,b in nearby_pairs(nodes,CONFIG['max_gap_m']):
        if (a,b) in existing:
            continue
        first,second=nodes[a],nodes[b]
        same=first.view==second.view
        support, negative=witness_by_cluster(a,b,nodes,hist,visible,cluster,views,
                                              require_source_coverage=verify_covisible and same)
        if not len(support):
            continue
        peak=float(support[-1])
        second_peak=float(support[-2]) if len(support)>1 else 0.
        if negative>=2 and second_peak<.45:
            conflict[a,b]=conflict[b,a]=True
            continue
        maximum_splits=COVISIBLE_CONFIG['max_same_view_split_groups'] if verify_covisible else 1
        if same and (second_peak<CONFIG['same_witness'] or negative>maximum_splits):
            continue
        if not same and (peak<CONFIG['cross_witness'] and (len(support)<2 or negative>0)):
            continue
        broaden=verify_covisible and not same
        contact_distance=COVISIBLE_CONFIG['cross_contact_distance_m'] if broaden else CONFIG['contact_m']
        proximity=contact_fraction(points[a],points[b],trees[a],trees[b],contact_distance)
        floor=(COVISIBLE_CONFIG['min_cross_contact'] if broaden else
               CONFIG['same_contact'] if same else CONFIG['cross_contact'])
        if proximity<floor:
            continue
        contact=min(proximity/.22,1)
        if same:
            geometry=.28+.33*(.60*peak+.40*second_peak)+.10*contact
        else:
            geometry=.25+.19*contact+.14*(.60*peak+.40*second_peak)
        conflict[a,b]=conflict[b,a]=False
        proposed.append(dict(a=a,b=b,direct=0.,witness=peak,witness_second=second_peak,
                             witness_groups=int(len(support)),distinct=negative,
                             geometry=float(geometry),contact=proximity,
                             kind='same_view_fragment' if same else 'low_overlap_cross_view',
                             link=True,negative=False,overlap=0,views=int(len(support))))
    return proposed,conflict


def mesh_bridge_candidates(nodes,xyz,edges,old,conflict,maximum_geometry=.49):
    groups=np.concatenate([np.full(len(n.points),i,np.int32) for i,n in enumerate(nodes)])
    points=np.concatenate([n.points for n in nodes])
    membership=csr_matrix((np.ones(len(points),np.int32),(points,groups)),shape=(len(xyz),len(nodes)))
    distance=np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)
    u,v=edges[distance<=MESH_CONFIG['short_edge_m']].T
    mesh=csr_matrix((np.ones(2*len(u),np.int32),(np.r_[u,v],np.r_[v,u])),shape=(len(xyz),len(xyz)))
    reachable=membership.copy()
    for _ in range(MESH_CONFIG['hops']):
        expanded=mesh@reachable
        expanded.data[:]=1
        reachable=reachable.maximum(expanded)
    contacts=((membership.T@reachable)-(membership.T@membership)).toarray()
    seen={(p['a'],p['b']) for p in old}
    connected=[]
    min_points=MESH_CONFIG['min_contact_points']
    for a,b in itertools.combinations(range(len(nodes)),2):
        p,q=nodes[a],nodes[b]
        count=min(contacts[a,b],contacts[b,a])
        if (a,b) in seen or conflict[a,b] or p.view==q.view or count<min_points:
            continue
        fraction=min(contacts[a,b]/len(p.points),contacts[b,a]/len(q.points))
        if fraction<MESH_CONFIG['min_contact_fraction']:
            continue
        strength=min(fraction/.10,1.)
        # Mesh adjacency supplies a weak link. No same-view exclusion is relaxed here.
        geometry=.29+(maximum_geometry-.29)*strength
        connected.append(dict(a=a,b=b,direct=0.,witness=0.,witness_second=0.,witness_groups=0,
                              distinct=0,geometry=float(geometry),contact=float(fraction),
                              kind='mesh_cross_view',link=True,negative=False,overlap=0,views=0,
                              link_points=int(count)))
    return connected,reachable.tocsc()


def mesh_source_evidence(nodes,views,extra,reach):
    # With no co-visible third view, compare the source appearance along the mesh connection.
    pair_vectors=[]
    indices=[]
    for i,row in enumerate(extra):
        if row['kind']!='mesh_cross_view':
            continue
        vectors=[]
        a,b=row['a'],row['b']
        for first,second in ((a,b),(b,a)):
            node=nodes[first]
            bridge=reach.indices[reach.indptr[second]:reach.indptr[second+1]]
            rep=np.intersect1d(node.points,bridge,assume_unique=True)
            view=views[node.view]
            seen=view.lookup[sample_ids(rep,64)]
            seen=seen[seen>=0]
            if len(seen)>=8:
                vectors.append(normalized(view.features[seen].mean(axis=0)))
        if len(vectors)==2:
            indices.append(i)
            pair_vectors.append(vectors)
    if not pair_vectors:
        return np.empty(0,np.int32),np.empty(0,np.float32)
    return np.array(indices),np.einsum('ij,ij->i',np.asarray(pair_vectors)[:,0],np.asarray(pair_vectors)[:,1])

def merge_view_unions(groups,nodes,views,labels,vertices):
    # Collapse fragments in the same 2D image before voting, so one image is one vote.
    union_nodes=[]
    index_groups=[]
    for group in groups:
        per_view={}
        for j in group:
            node=nodes[j]
            per_view.setdefault(node.view,[]).append(node)
        indices=[]
        for pieces in per_view.values():
            indices.append(len(union_nodes))
            sample=pieces[0]
            if len(pieces)>1:
                sample=replace(sample,points=np.unique(np.concatenate([p.points for p in pieces])))
            union_nodes.append(sample)
        index_groups.append(indices)
    return merge_masks(index_groups,union_nodes,views,labels,vertices)


def score_fresh(nodes,views,legacy,extra,rng,reach=None):
    # Keep all old edge scores and placebos fixed. Calibrate new edges from old geometric controls.
    if not extra:
        return dict(pixel_new=0,peak_mib=0,score_seconds=0,oom_retries=0)
    od=np.asarray([r['native'] for r in legacy])
    pix=np.asarray([r['pixel'] for r in legacy])
    pix_available=np.asarray([r['pixel_views']>=2 for r in legacy],dtype=bool)
    _,oreg=calibrate(legacy,od,np.ones(len(legacy),bool),.70,.18)
    _,lreg=calibrate(legacy,pix,pix_available,.88,.10)
    lengths=np.array([r['geometry'] for r in extra])
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    dense,count,retries=pixel_evidence(nodes,views,extra)
    native=np.asarray([views[nodes[r['a']].view].embeddings[nodes[r['a']].query] @
                       views[nodes[r['b']].view].embeddings[nodes[r['b']].query] for r in extra])
    reliable=count>=2
    if reach is not None:
        fill,affinity=mesh_source_evidence(nodes,views,extra,reach)
        needed=~reliable[fill]
        used=fill[needed]
        dense[used]=affinity[needed]
        reliable[used]=True
        for i in used:
            extra[i]['lseg_source_views']=True
    o=np.clip((native-oreg['center'])/oreg['scale'],-1,1)
    l=np.where(reliable,np.clip((dense-lreg['center'])/lreg['scale'],-1,1),0)
    sham_o,sham_l=o.copy(),l.copy()
    for label in ('same_view_fragment','low_overlap_cross_view','mesh_cross_view'):
        chosen=np.array([r['kind']==label for r in extra])
        sham_o[chosen]=shuffled(o[chosen],lengths[chosen],np.ones(chosen.sum(),bool),rng)
        sham_l[chosen]=shuffled(l[chosen],lengths[chosen],reliable[chosen],rng)
    influence=CONFIG['semantic_weight']*np.clip(1-lengths,.2,.8)
    scores=dict(Geometry=lengths,ODISE=lengths+influence*o,LSeg=lengths+influence*l,
                Fusion=lengths+influence*(o+l), ShuffleODISE=lengths+influence*(sham_o+l),
                ShuffleLSeg=lengths+influence*(o+sham_l))
    for i,pair in enumerate(extra):
        pair.update(native=float(native[i]),pixel=float(dense[i]),pixel_views=int(count[i]),
                    confidence={k:float(v[i]) for k,v in scores.items()})
    return dict(pixel_new=int(reliable.sum()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                score_seconds=time.monotonic()-start,oom_retries=retries)


def run_scene(scene,item,args):
    original=json.loads((args.legacy/scene/'associations.json').read_text())
    legacy=original['pairs']
    geometry=args.anchors/f'{scene}_geometry.npz'
    (args.out/geometry.name).symlink_to(geometry.resolve())
    with np.load(geometry) as data:
        xyz,edges=data['xyz'],data['edges']
    nodes=observations(item,scene,args.anchors,xyz)
    assert original['observations']==[node.key for node in nodes]
    views=[View.load(scene,f,len(xyz),args.projections,args.lseg,None) for f in item['frames']]
    labels=[owners(v) for v in views]
    hist,visible=view_histograms(nodes,views,labels)
    camera=viewpoint_clusters(scene,item['frames'])
    extra,conflict=new_pairs(nodes,xyz,hist,visible,camera,legacy,views,args.verify_covisible)
    reach=None
    if args.mesh_bridge:
        paths,reach=mesh_bridge_candidates(nodes,xyz,edges,legacy+extra,conflict,args.mesh_geometry_cap)
        extra.extend(paths)
    rng=np.random.default_rng(9757+int(scene[5:9]))
    gpu=score_fresh(nodes,views,legacy,extra,rng,reach)
    for row in legacy:
        row['kind']='legacy'
    pairs=legacy+extra
    link=np.asarray([p['link'] for p in pairs])
    folder=args.out/scene
    folder.mkdir()
    groups={}
    rejected={}
    for arm in ARMS:
        score=np.array([p['confidence'][arm] for p in pairs])
        region,blocked=merge_components(len(nodes),link,score,pairs,conflict)
        masks=merge_view_unions(region,nodes,views,labels,len(xyz))
        output=folder/arm
        output.mkdir()
        for i,payload in enumerate(masks):
            np.savez_compressed(output/f'{i}.npz',**payload)
        groups[arm]=region
        rejected[arm]=blocked
    record=dict(observations=original['observations'],groups=groups,pairs=pairs,
                rejections=rejected,camera_cluster=camera.tolist())
    (folder/'associations.json').write_text(json.dumps(record))
    kinds=Counter(row['kind'] for row in extra)
    return dict(nodes=len(nodes),added=dict(kinds),groups={k:len(v) for k,v in groups.items()},**gpu)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('legacy','anchors','projections','lseg','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--scene',action='append')
    parser.add_argument('--verify-covisible',action='store_true')
    parser.add_argument('--mesh-bridge',action='store_true')
    parser.add_argument('--mesh-geometry-cap',type=float,default=.49)
    args=parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is required for the new pair features')
    shared=json.loads((args.legacy/'manifest.json').read_text())
    manifest=json.loads((args.anchors/'manifest.json').read_text())['scenes']
    scenes=args.scene or shared['scenes']
    args.out.mkdir()
    start=time.monotonic()
    diag={}
    for scene in scenes:
        diag[scene]=run_scene(scene,manifest[scene],args)
        print(scene,diag[scene],flush=True)
    shared.update(scenes=scenes,mode='Expanded low-overlap links and independently witnessed fragments',
                  expansion_config=CONFIG,verify_covisible=args.verify_covisible)
    if args.verify_covisible:
        shared['covisible_config']=COVISIBLE_CONFIG
    if args.mesh_bridge:
        shared['mesh_bridge_config']=dict(MESH_CONFIG,geometry_cap=args.mesh_geometry_cap)
    (args.out/'manifest.json').write_text(json.dumps(shared,indent=2))
    (args.out/'diagnostics.json').write_text(json.dumps(dict(scenes=diag,seconds=time.monotonic()-start)))


if __name__=='__main__':
    main()
