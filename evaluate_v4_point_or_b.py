"""RegPix3D pipeline helpers from evaluate v4 point or b."""

import numpy as np

from scipy.sparse.csgraph import dijkstra

from scipy.spatial import cKDTree

import torch

from torch.nn.functional import normalize

from evaluate_v4_b_merge_and_fill import mesh_distances

from evaluate_v4_core_probe import load_pixel_banks

from evaluate_v4_point_selection import mesh_graph

from evaluate_v4_point_semantics import VOCABS, load_region_sources, sum_region_observations

from evaluate_v4_semantic_weights import inputs

from evaluate_v4_threshold_sweep import keys

SIMILARITY = .80

CONFLICT_GAP = .18

ODISE_SHARE = .60

LOCAL_FILL_SHARE = .30

BATCH = 4096

def per_camera_observations(vertices, rows, keep, observation, cameras, num_vertices):
    """Union raw (vertex, query) evidence, then give each camera group equal weight."""
    p, q, _ = observation
    if not len(p):
        return p, q, np.empty(0, np.float32)
    point_to_row = np.full(num_vertices, -1, np.int32)
    point_to_row[vertices] = np.arange(len(vertices))
    allowed = keep[p]
    q = q[allowed].astype(np.int64)
    selected = point_to_row[rows[p[allowed]]].astype(np.int64)
    assert (selected >= 0).all()
    key = np.unique(selected * len(cameras) + q)
    position, queries = np.divmod(key, len(cameras))
    camera_bin = position * (int(cameras.max()) + 1) + cameras[queries]
    weight = (1. / np.bincount(camera_bin)[camera_bin]).astype(np.float32)
    return position.astype(np.int32), queries.astype(np.int32), weight

def local_agreement(xyz, point_ids, offsets, kind, cameras, pixel, multiplicity):
    """Score uncertain A memberships against nearby reference points of that A."""
    out = np.zeros(len(point_ids), np.float32)
    for first, stop in zip(offsets[:-1], offsets[1:]):
        region = point_ids[first:stop]
        if len(region) < 6:
            continue
        active = np.flatnonzero(multiplicity[region]>1)
        if not len(active):
            continue
        refs = region[(kind[first:stop]>=2) & (cameras[first:stop]>=2)]
        if len(refs) < 6:
            refs = region[cameras[first:stop]>=2]
        if len(refs) < 6:
            continue
        samples = min(len(refs), 9)
        d, index = cKDTree(xyz[refs]).query(xyz[region[active]],k=samples,distance_upper_bound=.24)
        index = refs[np.minimum(index,len(refs)-1)]
        compatible = np.isfinite(d) & (index!=region[active,None])
        enough = compatible.sum(axis=1)>=5
        active,index,compatible=active[enough],index[enough],compatible[enough]
        for start in range(0,len(active),BATCH):
            sl=slice(start,start+BATCH)
            neighbor=torch.as_tensor(index[sl],device=pixel.device)
            weight=torch.as_tensor(compatible[sl],device=pixel.device)
            prototype=normalize((pixel[neighbor]*weight[:,:,None]).sum(1),dim=1)
            score=(prototype*pixel[region[active[sl]]]).sum(1)
            out[first+active[sl]] = score.cpu().numpy()
    return out

def choose_consensus(ids, vertices, native, camera_seen, kind, agreement, label_by_row):
    # Group equal-size ragged runs so their small candidate matrices can be
    # compared in parallel. Selecting a group never queries class text.
    order=np.argsort(ids,kind='stable')
    unique,start,count=np.unique(ids[order],return_index=True,return_counts=True)
    assert np.array_equal(unique,vertices)
    chosen=np.empty(len(vertices),np.int32)
    keep=np.zeros(len(ids),bool)
    winner_size=np.zeros(len(vertices),np.int16)
    winner_cams=np.zeros(len(vertices),np.int16)
    extra_cams=np.zeros(len(vertices),np.int16)
    conflict=np.zeros(len(vertices),bool)
    unresolved=conflict.copy()
    device=native.device
    cams=torch.as_tensor(camera_seen,device=device,dtype=torch.float32)
    priority=torch.as_tensor(kind,device=device)
    local=torch.as_tensor(agreement,device=device)
    labels=torch.as_tensor(label_by_row,device=device) if label_by_row is not None else None
    for size in np.unique(count):
        subset=np.flatnonzero(count==size)
        for begin in range(0,len(subset),BATCH):
            loc=subset[begin:begin+BATCH]
            candidates=torch.as_tensor(order[start[loc,None]+np.arange(size)],device=device)
            v=native[candidates]
            visual_same=(v @ v.transpose(1,2))>=SIMILARITY
            visual_same |= torch.eye(size,dtype=torch.bool,device=device)
            same=visual_same
            if labels is not None:
                x=labels[candidates]
                same=visual_same & (x[:,:,None]==x[:,None,:])
            groups=(same.float() @ cams[candidates]>0).sum(2)
            support=same.sum(2)
            single=cams[candidates].sum(2)
            extra=groups-same.mul(single[:,None,:]).amax(dim=2)
            score=(torch.log1p(groups.float()) + .18*priority[candidates]
                   + .80*local[candidates] + .04*torch.log1p(extra.clamp_min(0)))
            good=score.argmax(dim=1)
            ix=torch.arange(len(loc),device=device)
            winners=candidates[ix,good]
            friends=same[ix,good]
            # Distinct B ownership need not imply incompatible semantics.
            visually_conflicting=~visual_same[ix,good]
            rival=score.masked_fill(~visually_conflicting,-torch.inf).max(1).values
            gap=score[ix,good]-rival
            keep[candidates[friends].cpu().numpy()]=True
            chosen[loc]=winners.cpu().numpy()
            winner_cams[loc]=groups[ix,good].cpu().numpy()
            winner_size[loc]=support[ix,good].cpu().numpy()
            extra_cams[loc]=extra[ix,good].cpu().numpy()
            conflict[loc]=visually_conflicting.any(1).cpu().numpy()
            unresolved[loc]=(gap<CONFLICT_GAP).cpu().numpy()
    return dict(chosen=chosen,keep=keep,compatible_A=winner_size,cameras=winner_cams,extra_cameras=extra_cams,
                conflict=conflict,unresolved=unresolved)

def mapped_odise(joint, source, observation, count):
    vec=torch.empty((count,768),device='cuda')
    for start in range(0,count,BATCH):
        end=min(count,start+BATCH)
        r=sum_region_observations(source,observation,start,end)
        clip,native=(normalize(x,dim=1) for x in r.split((768,256),dim=1))
        zeros=torch.zeros((len(r),512),device='cuda')
        _, a,b=joint.terms(zeros,clip,native,torch.ones(len(r),device='cuda',dtype=torch.bool))
        vec[start:end]=normalize(a+b,dim=1)
    return vec

def local_uncovered(graph, xyz, pixel, regional, fields, group, reliable, outside, camera_count):
    """Refine pixel-only vertices when connected local semantic anchors agree."""
    probes=np.flatnonzero(outside & (camera_count>=2))
    anchors=np.flatnonzero(reliable)
    changed=np.zeros(len(xyz),bool)
    if not len(probes) or not len(anchors):
        return changed
    first=graph[probes]
    reach=((first @ graph)+first)[:,anchors].tocsr()
    for start in range(0,len(probes),BATCH):
        stop=min(start+BATCH,len(probes))
        rows,col=reach[start:stop].nonzero()
        p=probes[start:stop][rows]
        seeds=anchors[col]
        close=np.linalg.norm(xyz[p]-xyz[seeds],axis=1)<=.15
        p,seeds,rows=p[close],seeds[close],rows[close]
        if not len(p):
            continue
        key,inverse=np.unique(rows.astype(np.int64)*len(xyz)+group[seeds],return_inverse=True)
        batch_rows, _=np.divmod(key,len(xyz))
        sizes=np.bincount(inverse,minlength=len(key))
        dest=torch.as_tensor(inverse,device=pixel.device)
        px=torch.zeros((len(key),pixel.shape[1]),device=pixel.device)
        px.index_add_(0,dest,pixel[seeds])
        candidate=probes[start:stop][batch_rows]
        similarity=(normalize(px,dim=1)*pixel[candidate]).sum(1).cpu().numpy()
        starts=np.r_[0,np.flatnonzero(np.diff(batch_rows))+1,len(batch_rows)]
        accepted=[]
        for a,b in zip(starts[:-1],starts[1:]):
            top=a+int(similarity[a:b].argmax())
            competition=np.delete(similarity[a:b],top-a)
            best=similarity[top]
            if sizes[top]>=3 and best>=(.86 if len(competition) else .92):
                if not len(competition) or best-float(competition.max())>=.06:
                    accepted.append(top)
        if not accepted:
            continue
        chosen=np.asarray(accepted)
        slots=np.full(len(key),-1,np.int32)
        slots[chosen]=np.arange(len(chosen))
        selected=slots[inverse]>=0
        o=torch.zeros((len(chosen),regional.shape[1]),device=pixel.device)
        o.index_add_(0,torch.as_tensor(slots[inverse[selected]],device=pixel.device,dtype=torch.long),
                     regional[seeds[selected]])
        take=candidate[chosen]
        fields[take]=(1-LOCAL_FILL_SHARE)*fields[take] + LOCAL_FILL_SHARE*normalize(o,dim=1)
        changed[take]=True
    return changed

def fill_without_projection(xyz,graph,visible,fields,confidence):
    # Continue within the mesh when any observed source is reachable.
    # Retain a zero-confidence nearest-point vector for isolated components.
    missing=np.flatnonzero(~visible)
    unknown=np.zeros(len(xyz),bool)
    if not len(missing):
        return unknown
    valid=np.flatnonzero(visible)
    if not len(valid):
        raise ValueError('Cannot fill point semantics without a valid RGB-D projection')
    distances,_,owners=dijkstra(mesh_distances(graph,xyz),indices=valid,directed=False,
                                min_only=True,return_predecessors=True)
    src=owners[missing]
    unreachable=src<0
    if unreachable.any():
        _,near=cKDTree(xyz[valid]).query(xyz[missing[unreachable]],k=1)
        src[unreachable]=valid[near]
    fields[missing]=fields[src]
    confidence[missing]=np.where(unreachable,0.,.18*np.exp(-distances[missing]/.30))
    unknown[missing[unreachable]]=True
    return unknown

def readout(features,queries):
    result={n:[] for n in VOCABS}
    for vectors in features.split(8192):
        for n,q in queries.items():
            result[n].append((vectors@q.T).argmax(1).short().cpu().numpy())
    return {n:np.concatenate(v) for n,v in result.items()}

@torch.inference_mode()
def prepare_point_context(scene, base, stage, joint, *, prepared=None, geometry=None, pixel_stats=None):
    meta,frames,data,observations,kind,_=inputs(stage,base,scene,prepared=prepared)
    n=meta['vertices']
    if geometry is None:
        with np.load(stage/'mesh.npz',allow_pickle=False) as z:
            xyz=z['xyz']
        graph=mesh_graph(stage,xyz)
    else:
        xyz,graph=geometry
    ids=data['points']
    aa=np.repeat(np.arange(len(data['points_offsets'])-1,dtype=np.int32),np.diff(data['points_offsets']))
    all_a=np.bincount(ids,minlength=n)>0
    verts=np.flatnonzero(all_a)
    entries=keys(frames)
    _,camera=np.unique([frames[i].camera for i,_ in entries],return_inverse=True)
    camera=camera.ravel()
    obs_rows,obs_q,_=observations
    camera_seen=np.zeros((len(ids),int(camera.max(initial=-1))+1),bool)
    camera_seen[obs_rows,camera[obs_q]]=True
    num_cameras=camera_seen.sum(1)
    native=torch.empty((len(ids),256),device='cuda')
    source=load_region_sources(base,scene,frames)
    for start in range(0,len(ids),BATCH):
        end=min(len(ids),start+BATCH)
        native[start:end]=normalize(sum_region_observations(source[:,768:],observations,start,end),dim=1)
    if pixel_stats is None:
        _,bank,pooled,have=load_pixel_banks(frames,n,stage)
        del bank
    else:
        pooled,have=pixel_stats
    camera_count=have.sum(axis=0)
    visible=camera_count>0
    pixel=normalize(pooled,dim=1)
    del pooled,have
    agreement=local_agreement(xyz,ids,data['points_offsets'],kind,num_cameras,pixel,
                              np.bincount(ids,minlength=n))
    mapped=torch.empty((n,768),device='cuda')
    for start in range(0,n,8192):
        mapped[start:start+8192]=normalize(joint.pixel_only(pixel[start:start+8192]),dim=1)
    return dict(xyz=xyz, graph=graph, ids=ids, aa=aa, all_a=all_a, verts=verts,
                camera=camera, observation=observations, camera_seen=camera_seen,
                kind=kind, native=native, source=source, camera_count=camera_count,
                visible=visible, pixel=pixel, agreement=agreement, mapped=mapped,
                frames=frames, a_count=len(data['points_offsets'])-1)

@torch.inference_mode()
def point_field(context, joint, active=None, queries=None, *, consensus=None, fill_grey=True):
    xyz,graph,ids,aa,all_a,verts=(context[k] for k in ('xyz','graph','ids','aa','all_a','verts'))
    native,camera_seen,kind,agreement,observations,camera,source=(
        context[k] for k in ('native','camera_seen','kind','agreement','observation','camera','source')
    )
    visible,camera_count,pixel,mapped=(context[k] for k in ('visible','camera_count','pixel','mapped'))
    n=len(xyz)
    predictions={}
    if consensus is None:
        choice=choose_consensus(ids,verts,native,camera_seen,kind,agreement,active)
        raw=per_camera_observations(verts,ids,choice['keep'],observations,camera,n)
    else:
        choice,raw=consensus
    od=mapped_odise(joint,source,raw,len(verts))
    regional=torch.zeros_like(mapped)
    regional[verts]=od
    fields=mapped.clone()
    chosen=choice['chosen']
    alpha=np.where(choice['unresolved'],.0,ODISE_SHARE).astype(np.float32)
    local_alpha=torch.as_tensor(alpha,device='cuda')
    fields[verts]=(1-local_alpha[:,None])*fields[verts]+local_alpha[:,None]*od
    c=np.zeros(n,np.float32)
    c[visible]=np.where(camera_count[visible]>=2,.37,.25)
    effective=np.minimum(np.maximum(choice['compatible_A']-1,0),choice['extra_cameras'])
    c[verts]=np.minimum(.95,.43+.10*(choice['cameras']>=2)+.06*kind[chosen]
                         +.10*np.minimum(effective,2))
    c[verts[choice['unresolved']]]=.38
    group=np.full(n,-1,np.int32)
    group[verts]=aa[chosen] if active is None else active[chosen]
    reliable=all_a & (c>=.65)
    if queries is not None:
        predictions['visible_pixel_fill']=readout(fields,queries)
        for pred in predictions['visible_pixel_fill'].values():
            pred[~visible]=-1
    refined=local_uncovered(graph,xyz,pixel,regional,fields,group,reliable,visible&~all_a,camera_count)
    c[refined]=.48
    if queries is not None:
        predictions['visible']=readout(fields,queries)
        for pred in predictions['visible'].values():
            pred[~visible]=-1
    unseen_disconnected=(fill_without_projection(xyz,graph,visible,fields,c)
                         if fill_grey else np.zeros(n,bool))
    if queries is not None:
        predictions['full']=readout(fields,queries)
    region_conflict=np.zeros(n,bool); region_conflict[verts]=choice['conflict']
    unresolved=np.zeros(n,bool); unresolved[verts]=choice['unresolved']
    splits={'in_A':all_a,'A_conflicts':region_conflict,'A_unresolved':unresolved,
            'no_A_visible':visible&~all_a,'neighbor_refined':refined,'unobserved':~visible}
    archive=dict(confidence=c,group=group,
                            feature_vertices=np.arange(n,dtype=np.int32),a_vertices=verts,
                            a_candidate_count=choice['compatible_A'],a_camera_count=choice['cameras'],
                            a_extra_camera_count=choice['extra_cameras'],
                            selected_A_flat_row=chosen,semantic_conflict=region_conflict,
                            unresolved=unresolved,local_refine=refined,unobserved=~visible,
                            no_mesh_evidence=unseen_disconnected)
    return fields,archive,predictions,splits
