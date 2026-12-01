"""Evaluate V4 point selection and fallback anchors with no 50% bidirectional match."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from evaluate_v4_core_probe import MIN_OVERLAP, load_pixel_banks, lseg_scores
from evaluate_v4_core_probe import select_anchors
from evaluate_v4_threshold_sweep import (
    Recipe, direct_overlaps, feature_references, keys, load_scene, mask_measurements,
    mask_score, native_truth, projected_masks, retrieve, score_target, seed_core, summarize_mask,
)
from sonata_full_data import save_json


def mesh_graph(evidence,xyz):
    with np.load(evidence/'mesh.npz',allow_pickle=False) as mesh:
        if 'edges' in mesh:
            edges = mesh['edges']
            if (edges.ndim != 2 or edges.shape[1] != 2
                    or not np.issubdtype(edges.dtype, np.integer)
                    or np.any(edges < 0) or np.any(edges >= len(xyz))
                    or np.any(edges[:, 0] >= edges[:, 1])):
                raise ValueError(f'{evidence}: invalid archived mesh graph')
            u, v = edges.T
        else:
            faces = mesh['faces']
            edges = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
            valid = np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)<=.065
            u, v = edges[valid].T
    n=len(xyz)
    return csr_matrix((np.ones(2*len(u),bool),(np.r_[u,v],np.r_[v,u])),shape=(n,n))


def component_mask(allowed,graph,seed=None):
    result=np.zeros(len(allowed),bool)
    idx=np.flatnonzero(allowed)
    if not len(idx):
        return result
    _,labels=connected_components(graph[idx][:,idx],directed=False)
    keep = labels==np.bincount(labels).argmax() if seed is None else np.isin(labels,labels[seed[idx]])
    result[idx[keep]]=True
    return result


def masks_by_camera(point_masks,indices,cameras):
    cameras_at=cameras[indices]
    return {c:np.unique(np.concatenate([point_masks[q] for q in indices[cameras_at==c]]))
            for c in np.unique(cameras_at)}


def camera_positive(point_masks,indices,cameras,vertices):
    out=np.zeros(vertices,np.uint8)
    for covered in masks_by_camera(point_masks,indices,cameras).values():
        out[covered]+=1
    return out


def weak_local_seeds(frames,entries,point_masks,cameras,anchor,seed,hits,fractions):
    """Recover verified parts without assigning all of a weaker matching region."""
    i,q=anchor
    source=frames[i]
    choices=[]
    for x,(j,k) in enumerate(entries):
        view=frames[j]
        if source.camera==view.camera or hits[x]<MIN_OVERLAP:
            continue
        vertices=point_masks[x]
        comparable=np.count_nonzero(source.lookup[vertices]>=0)
        visible=np.count_nonzero(seed[view.ids])
        asymmetric=hits[x]>=.75*comparable and hits[x]>=.10*visible
        coherent=fraction_fallback(fractions[x],source.embeddings[q],view.embeddings[k])
        if asymmetric or coherent:
            choices.append(x)
    votes=camera_positive(point_masks,np.asarray(choices,np.int32),cameras,len(seed))
    two = seed & (votes>=1)
    three = seed & (votes>=2)
    # A new anchor must be a verified pair in two new independent camera groups.
    # Only their common points attached to the original anchor supply local seeds.
    reanchor=np.zeros_like(seed)
    witnessed=set()
    for position,a in enumerate(choices[:-1]):
        j,_=entries[a]
        p=point_masks[a]
        for b in choices[position+1:]:
            k,_=entries[b]
            if cameras[a]==cameras[b]:
                continue
            q_points=point_masks[b]
            common=np.intersect1d(p,q_points,assume_unique=True)
            if len(common)<MIN_OVERLAP:
                continue
            local=common[seed[common]]
            if len(local)<MIN_OVERLAP:
                continue
            if (len(common)<.50*np.count_nonzero(frames[k].lookup[p]>=0) or
                    len(common)<.50*np.count_nonzero(frames[j].lookup[q_points]>=0)):
                continue
            reanchor[local]=True
            witnessed.update((a,b))
    seeds={k:v if v.sum()>=MIN_OVERLAP else np.zeros_like(seed)
           for k,v in (('local_two',two),('local_three',three),('reanchor',reanchor))}
    return seeds,np.asarray(choices,np.int32),len(witnessed)


def fraction_fallback(fraction,first,second):
    return fraction>=.30 and float(first@second)>=.65


def proposals(frames,entries,entry_ids,anchor,seed,core,strong):
    refs=feature_references(frames,entries,anchor,strong)
    measurements=mask_measurements(frames,seed,refs)
    preserved=np.asarray([entry_ids[anchor]],np.int32)
    base=retrieve(Recipe('anchor',.25,None,'off',None),measurements,preserved)
    if not core.any():
        return base
    additional=retrieve(Recipe('core',.15,None,'cosine',.65),
                        mask_measurements(frames,core,refs),preserved)
    return np.union1d(base,additional)


def evidence_for_points(frames,entries,point_masks,cameras,selected,core):
    """Compute independent positive and repeated explicit rival observations."""
    support=masks_by_camera(point_masks,selected,cameras)
    positive=np.zeros(len(core),np.uint8)
    for covered in support.values():
        positive[covered]+=1
    if not core.any():
        return positive,np.zeros_like(positive)
    by_frame=defaultdict(list)
    for x in selected:
        i,q=entries[x]
        by_frame[i].append(q)
    rival_per_cam=defaultdict(list)
    for i,chosen in by_frame.items():
        frame=frames[i]
        visible=core[frame.ids]
        if visible.sum()<MIN_OVERLAP or not frame.masks[chosen][:,visible].any():
            continue
        shared=frame.masks[:,visible].sum(axis=1)
        count=frame.masks.sum(axis=1)
        separate=(count>=MIN_OVERLAP)&(shared<=.05*count)&(shared<=.05*visible.sum())
        separate[chosen]=False
        if separate.any():
            rival_per_cam[frame.camera].append(frame.ids[frame.masks[separate].any(axis=0)])
    rivals=np.zeros(len(core),np.uint8)
    for c,parts in rival_per_cam.items():
        negative=np.setdiff1d(np.unique(np.concatenate(parts)),support[c],assume_unique=True)
        rivals[negative]+=1
    return positive,rivals


def select_points(xyz,graph,banks,core,positive,rivals,*,candidate_features=None):
    base=core|(positive>=2)
    opposed=(rivals>=2)&(rivals>=positive)&~core
    connected=component_mask(base,graph,core)
    consistent=base&~opposed
    strict=component_mask(consistent,graph,core)
    # Preserve well-observed surface components across seams in the reconstruction.
    independent_parts=consistent&(positive>=3)&(rivals==0)
    connected_or_confirmed=component_mask(consistent,graph,core|independent_parts)
    # Only comparably positioned outside evidence becomes a semantic reference.
    reliable=core|(strict&(positive>=3)&(rivals==0))
    exterior=(positive==0)&(rivals>=2)
    candidates=np.flatnonzero((positive>=1)&~reliable)
    _,count,accept,reject,_=lseg_scores(xyz,candidates,reliable,exterior,banks,
                                       candidate_features=candidate_features)
    up=np.zeros(len(core),bool)
    down=np.zeros(len(core),bool)
    up[candidates]=accept
    down[candidates]=reject
    # Pixel evidence can veto a confirmed but contested point, or admit a
    # single-mask point only when attached to a confirmed part of the object.
    gated=base&~(down&(rivals>=1))
    may_extend=(positive==1)&up&~opposed
    nearby=component_mask(strict|may_extend,graph,strict)
    addable=nearby&may_extend
    semantic=gated|addable
    geometry=gated.copy()
    budget=int(addable.sum())
    if budget:
        alternatives=(positive==1)&~opposed
        reachable=component_mask(strict|alternatives,graph,strict)&alternatives
        ids=np.flatnonzero(reachable)
        distance,_=cKDTree(xyz[strict]).query(xyz[ids],k=1)
        assert len(ids)>=budget
        geometry[ids[np.argsort(distance,kind='stable')[:budget]]]=True
    veto=down&(rivals>=1)
    return dict(two_groups=base,connected=connected,repeated_rival=consistent,both=strict,
                connected_or_confirmed=connected_or_confirmed,
                both_lseg=(strict&~veto)|addable,
                connected_or_confirmed_lseg=(connected_or_confirmed&~veto)|addable,
                lseg_veto=gated,lseg_attach=semantic,matched_geometry_attach=geometry),int((count>=2).sum())


def report_masks(outputs,gt,reference):
    base=outputs[reference]
    target,known,*_=gt
    rows={}
    for name,selected in outputs.items():
        gained=selected&~base
        dropped=base&~selected
        rows[name]=dict(**mask_score(np.flatnonzero(selected),gt),
                        add_true=int((gained&target&known).sum()),add_false=int((gained&~target&known).sum()),
                        drop_true=int((dropped&target&known).sum()),drop_false=int((dropped&~target&known).sum()))
    return rows


def analyze(root,cohort,stage,plan,save_arrays=False,weak_focused=False):
    rows=[]
    inventory={}
    for scene in cohort:
        start=time.monotonic()
        evidence,meta,xyz,frames,anchors,seen=load_scene(stage,scene,plan)
        entries=keys(frames)
        point_masks=projected_masks(frames,entries)
        cameras=np.asarray([frames[i].camera for i,_ in entries])
        entry_ids={key:i for i,key in enumerate(entries)}
        graph=mesh_graph(evidence,xyz)
        banks=load_pixel_banks(frames,len(xyz),evidence)
        if weak_focused:
            anchors=select_anchors(frames,plan['anchor_seed'],80)
        predicted=[]
        for anchor in anchors:
            seed,hits,fractions=direct_overlaps(frames,anchor,entries,len(xyz))
            core,strong=seed_core(entries,point_masks,frames,anchor,seed,hits,fractions,.50)
            if weak_focused and core.any():
                continue
            pool=proposals(frames,entries,entry_ids,anchor,seed,core,strong)
            positive,rivals=evidence_for_points(frames,entries,point_masks,cameras,pool,core)
            selected_union=positive>0
            metadata={}
            if core.any():
                outputs,metadata['scoreable']=select_points(xyz,graph,banks,core,positive,rivals)
                outputs.update(core=core,union=selected_union,anchor=seed)
                ref='two_groups'
            else:
                local,choices,witnessed=weak_local_seeds(frames,entries,point_masks,cameras,anchor,seed,hits,fractions)
                source_cam=frames[anchor[0]].camera
                enough_visible={f.camera for f in frames if f.camera!=source_cam and
                                seed[f.ids].sum()>=MIN_OVERLAP}
                enough_hits=set(cameras[(cameras!=source_cam)&(hits>=MIN_OVERLAP)].tolist())
                metadata.update(reanchored_proposals=witnessed,weak_candidates=len(choices),
                                local_seeds={k:int(v.sum()) for k,v in local.items()},
                                independent_visible_cameras=len(enough_visible),
                                independent_mask_cameras=len(enough_hits))
                pool=np.union1d(pool,choices)
                positive=camera_positive(point_masks,pool,cameras,len(seed))
                origin=component_mask(seed,graph)
                outputs=dict(anchor=seed,single_component=origin,raw_two=positive>=2,
                             abstain=np.zeros_like(seed),union=positive>0)
                for name,local_core in local.items():
                    if not local_core.any():
                        outputs[name]=origin
                        outputs[name+'_lseg']=origin
                        outputs[name+'_preserve_anchor']=seed
                        continue
                    # The broad pool is still screened independently after choosing a local seed.
                    p,n=evidence_for_points(frames,entries,point_masks,cameras,pool,local_core)
                    result,_=select_points(xyz,graph,banks,local_core,p,n)
                    outputs[name]=result['repeated_rival']
                    outputs[name+'_lseg']=result['lseg_attach']
                    outputs[name+'_preserve_anchor']=seed|result['both']
                ref='single_component'
            predicted.append((anchor,core,pool,metadata,outputs,ref))
        # Region decisions for all sampled anchors have been made before opening GT.
        labels,names=native_truth(meta,xyz)
        for anchor,core,pool,metadata,outputs,ref in predicted:
            f,q=anchor
            truth=score_target(frames[f],q,labels,names,seen)
            tag=f'{scene}-{frames[f].name}-{q}'
            data=dict(scene=scene,frame=frames[f].name,query=q,core_points=int(core.sum()),
                     candidate_masks=len(pool),**metadata)
            if truth is not None:
                data.update(category=truth[-1],arms=report_masks(outputs,truth,ref))
            rows.append(data)
            if save_arrays:
                dest=root/'masks'/f'{tag}.npz'
                np.savez_compressed(dest,**{k:np.flatnonzero(v).astype(np.int32) for k,v in outputs.items()})
        inventory[scene]=dict(frames=len(frames),anchors=len(anchors),examined=len(predicted),seconds=time.monotonic()-start)
        print(f'{scene} frames={len(frames)} analyzed={len(predicted)} strong={sum(x[1].any() for x in predicted)}/{len(anchors)} '
              f'{inventory[scene]["seconds"]:.1f}s',flush=True)
        del banks
    return rows,inventory


def summary(rows):
    result={}
    for group in ('strong','no_strong'):
        chosen=[r for r in rows if (r['core_points']>0)==(group=='strong')]
        known=[r for r in chosen if 'arms' in r]
        arms={}
        if known:
            for name in known[0]['arms']:
                scores=[x['arms'][name] for x in known]
                arms[name]=dict(**summarize_mask(scores),**{k:sum(a[k] for a in scores)
                                for k in ('add_true','add_false','drop_true','drop_false')})
        available={}
        if group=='no_strong':
            available={n:sum(r['local_seeds'][n]>0 for r in known)
                       for n in ('local_two','local_three','reanchor')}
        result[group]=dict(anchors=len(chosen),evaluated=len(known),rescued=available,arms=arms)
    return result


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--cohort',choices=('dev','prior_val','novel'),required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--weak-focused', action='store_true',
                        help='Sample up to 80 source views and evaluate only anchors without strong matches')
    args=parser.parse_args()
    root=args.run
    plan=json.loads((root/'plan.json').read_text())
    out=args.out or root/args.cohort
    out.mkdir(parents=True,exist_ok=True)
    (out/'masks').mkdir(exist_ok=True)
    if args.cohort=='novel':
        cohort,stage=plan['novel'],Path(plan['evidence'])
    else:
        prior=plan['prior']
        cohort=prior['dev' if args.cohort=='dev' else 'val']
        stage=Path(prior['evidence'])
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    rows,scenes=analyze(out,cohort,stage,plan,
                        save_arrays=args.cohort=='novel' and not args.weak_focused,
                        weak_focused=args.weak_focused)
    save_json(out/'summary.json',dict(cohort=args.cohort,scenes=scenes,seconds=time.monotonic()-start,
                                     peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                                     result=summary(rows),per_anchor=rows))


if __name__=='__main__':
    main()
