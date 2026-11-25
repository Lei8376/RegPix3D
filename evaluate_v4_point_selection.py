"""RegPix3D pipeline helpers from evaluate v4 point selection."""

from collections import defaultdict

import numpy as np

from scipy.sparse import csr_matrix

from scipy.sparse.csgraph import connected_components

from scipy.spatial import cKDTree

from evaluate_v4_core_probe import MIN_OVERLAP, lseg_scores

from evaluate_v4_threshold_sweep import Recipe, feature_references, mask_measurements, retrieve

def mesh_graph(evidence,xyz):
    with np.load(evidence/'mesh.npz',allow_pickle=False) as mesh:
        faces=mesh['faces']
    edges=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    valid=np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)<=.065
    u,v=edges[valid].T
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

def select_points(xyz,graph,banks,core,positive,rivals):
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
    _,count,accept,reject,_=lseg_scores(xyz,candidates,reliable,exterior,banks)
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
