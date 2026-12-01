"""Compare semantic-only A consensus with conservative B and the archived V3 teacher."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_b_merge_and_fill import mesh_distances
from evaluate_v4_core_probe import load_pixel_banks
from evaluate_v4_point_selection import mesh_graph
from evaluate_v4_point_semantics import (
    VOCABS, load_region_sources, sum_region_observations,
)
from evaluate_v4_semantic_weights import inputs
from evaluate_v4_threshold_sweep import keys
from sonata_full_data import save_json
from sonata_teacher_readout import confusion, metrics


SIMILARITY = .80
CONFLICT_GAP = .18
ODISE_SHARE = .60
LOCAL_FILL_SHARE = .30
BATCH = 4096


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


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


def choose_consensus(ids, vertices, native, camera_seen, kind, agreement, label_by_row, *,
                     feature_rows=None, batch=BATCH):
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
    feature_rows = torch.as_tensor(feature_rows, device=device) if feature_rows is not None else None
    for size in np.unique(count):
        subset=np.flatnonzero(count==size)
        # Bound the temporary pairwise matrix for vertices shared by many A.
        step = min(batch, max(1, 2**20 // (size * size))) if feature_rows is not None else batch
        for begin in range(0,len(subset),step):
            loc=subset[begin:begin+step]
            candidates=torch.as_tensor(order[start[loc,None]+np.arange(size)],device=device)
            v=native[candidates if feature_rows is None else feature_rows[candidates]]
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


def a_to_b_map(merge,s,n):
    with np.load(merge/s/'core_dual.npz',allow_pickle=False) as z:
        parent=z['fragments']; sizes=np.diff(z['fragment_offsets'])
    mapping=np.full(n,-1,np.int32)
    mapping[parent]=np.repeat(np.arange(len(sizes),dtype=np.int32),sizes)
    assert (mapping>=0).all()
    return mapping


def evaluate_predictions(predict, selection, truth, slices, confidence):
    counts={}; audit={}
    for n in VOCABS:
        nclasses=int(n)
        y=truth[n]
        counts[n]={}
        audit[n]={}
        for name,rows in predict.items():
            pred=rows[n]
            counts[n][name]={tag:np.stack(confusion(pred[domain],y[domain],nclasses))
                              for tag,domain in slices.items()}
            good=(y>=0)&(pred>=0)
            matches={}
            if name in selection:
                for tag,mask in selection[name].items():
                    valid=good&mask
                    matches[tag]=[int((valid&(pred==y)).sum()),int(valid.sum())]
            if name in confidence:
                c=confidence[name]
                for tag, mask in (('conf_high',c>=.72),('conf_mid',(c>=.40)&(c<.72)),
                                  ('conf_low',(c>0)&(c<.40)),('conf_zero',c==0)):
                    valid=good&mask
                    matches[tag]=[int((valid&(pred==y)).sum()),int(valid.sum())]
            if matches:
                audit[n][name]=matches
    return counts,audit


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


@torch.inference_mode()
def run(scene, base, merge, stage, v3, out, joint, queries):
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    context=prepare_point_context(scene,base,stage,joint)
    xyz,frames,visible,all_a,mapped=(context[k] for k in ('xyz','frames','visible','all_a','mapped'))
    n=len(xyz)
    # Exact historical V3 feature coverage and cosine readout, from the
    # cached all-frame teacher export, with no student fallback.
    with np.load(v3/'eval-allview-selection-0130/image-readout'/f'{scene}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['frames'],[f.name for f in frames])
        v3_ids=z['f3d_idx']
        v3pred={n:np.full(len(xyz),-1,np.int16) for n in VOCABS}
        for name in VOCABS:
            v3pred[name][v3_ids]=z[f'label{name}']
    v3coverage=np.zeros(n,bool)
    v3coverage[v3_ids]=True
    methods={'V3':v3pred,'LSeg_visible':readout(mapped,queries)}
    for pred in methods['LSeg_visible'].values():
        pred[~visible]=-1
    mapping=a_to_b_map(merge,scene,context['a_count'])
    confidence={}; splits={}; experiment={}
    folder=out/scene
    folder.mkdir(exist_ok=True)
    for name,active in (('point_only',None),('B_constrained',mapping[context['aa']])):
        started=time.monotonic()
        fields,archive,predictions,splits[name]=point_field(context,joint,active,queries)
        methods[name+'_visible_pixel_fill']=predictions['visible_pixel_fill']
        methods[name+'_visible']=predictions['visible']
        methods[name]=predictions['full']
        confidence[name]=archive['confidence']
        np.save(folder/f'{name}-f3d.npy',fields.cpu().numpy())
        np.savez_compressed(folder/f'{name}-confidence.npz',**archive)
        experiment[name]=dict(semantic_conflict=int(archive['semantic_conflict'].sum()),
                              unresolved=int(archive['unresolved'].sum()),
                              local_refine=int(archive['local_refine'].sum()),
                              unobserved=int((~visible).sum()),
                              no_mesh_evidence=int(archive['no_mesh_evidence'].sum()),
                              seconds=time.monotonic()-started)
        del fields
    if not np.all(all_a<=visible):
        raise ValueError(f'{scene}: A contains an unobserved vertex')
    # All semantic outputs and confidence scores are fixed before reading GT.
    with np.load(v3/'validation'/f'{scene}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(xyz,z['coord'])
        truth={n:z[f'truth{n}'] for n in VOCABS}
    split={'full':np.ones(n,bool),'common_visible':visible&v3coverage,
           'common_all':v3coverage,'observed_no_A':visible&~all_a,'in_A':all_a}
    c,a=evaluate_predictions(methods,splits,truth,split,confidence)
    np.savez_compressed(folder/'predictions.npz',v3coverage=v3coverage,all_a=all_a,visible=visible,
                        **{f'{p}_{n}':x for p,d in methods.items() for n,x in d.items()})
    r=dict(points=n,A_vertices=int(all_a.sum()),visible=int(visible.sum()),v3_count=len(v3_ids),
           frames=len(frames),methods=experiment,seconds=time.monotonic()-t,
           peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
    return r,c,a


def summaries(counts):
    return {n:{arm:{d:metrics(cm,np.ones(int(n),bool)) for d,cm in ds.items()}
               for arm,ds in pieces.items()} for n,pieces in counts.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--v3',type=Path,default=Path('/data/datasets/sonata-v3'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    joint=JointCalibration.from_file(args.v3/'inputs/joint-projection.npz')
    queries={n:normalize(q,dim=1) for n,q in joint.queries.items()}
    heldout=args.root/'semantic-weight-ablation/heldout-anchors'
    layouts=[
        (['scene0518_00','scene0578_00'],args.root/'all-view-anchors',args.root/'fragment-merge'),
        ((heldout/'scenes.txt').read_text().split(),heldout,args.root/'instance-b-pilot/heldout-merge'),
    ]
    results={}
    totals={n:{} for n in VOCABS}
    for scenes,base,merge in layouts:
        for s in scenes:
            row,ct,audit=run(s,base,merge,args.evidence/s,args.v3,args.out,joint,queries)
            results[s]=dict(**row,semantic=summaries(ct),subsets=audit)
            for n,by_arm in ct.items():
                for arm,by_domain in by_arm.items():
                    target=totals[n].setdefault(arm,{})
                    for d,cm in by_domain.items():
                        target[d]=target.get(d,0)+cm
            save_json(args.out/'summary.json',dict(scenes=results,pooled=summaries(totals)))
            print(s,row,flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':
    main()
