"""Compare single-feature F3D fusion on independent official ScanNet validation rooms."""

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as source
from build_sonata_v1_data import (RAW, camera_mean, frame_inputs, graph_for, load_mesh, projected_anchors,
                                  refine_ownership, release_idle_cuda_memory)
from evaluate_v2_calibrated_local import neighbor_gains, nudge_lseg, one_batch
from evaluate_v2_fused_targets import gpu, standardize
from evaluate_v2_fusion_policy import cluster_prototypes, summarize_counts
from evaluate_v2_visual_svd import confusion
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from f3d_view_evidence import summarize_splits
from refine_full_view_masks import dual_confidence_at_vertices
from sonata_full_data import ROOT, ThermalGuard, save_json, split_lists
from sweep_odise_upstream_caps import associate, baseline, refiner_frames


VOCABS = ('20','200')
ARMS = ('LSeg','ODISE','Residual075','UniformODISE','NeighborGain','MeanNeighborGain',
        'RepeatWeight','RepeatResidual','KMeansLSeg','EMeansLSeg')


def scene_pool(old, frames, count):
    candidates = {}
    for scene in sorted(split_lists()['val']):
        room = scene.split('_')[0]
        geom = ROOT/'val'/f'{scene}.npz'
        folder = ROOT/'assets'/'val'/scene
        rgb_cache = source.DATA.parent/'odise_features'/scene
        if room in old or room in candidates or not geom.is_file():
            continue
        if not (folder/f'{scene}.sens-header').exists() or not (folder/f'{scene}_vh_clean_2.labels.ply').exists():
            continue
        with np.load(geom,allow_pickle=False) as f:
            if 'coord200' in f and not np.array_equal(f['coord'],f['coord200']):
                continue
        if sum(1 for _ in rgb_cache.glob('*_odise.npz'))>=frames:
            candidates[room] = scene
    pool = list(candidates.values())
    if len(pool)<count:
        raise ValueError(f'Only {len(pool)} validation rooms available')
    sample = [pool[i] for i in np.linspace(0,len(pool)-1,count,dtype=int)]
    hold = [k for k in pool if k not in sample]
    return sample,hold


def reuse_v1_shape(frozen, original, original_soft, known, centroid, names):
    if frozen is None:
        return None, 'replayed'
    if (not np.array_equal(frozen['known'], known) or frozen['frames'].tolist() != names
            or not np.array_equal(frozen['group_clip'], centroid[:, :768])
            or not np.array_equal(frozen['group_native'], centroid[:, 768:])):
        return None, 'replayed-cache-alignment'
    owner = frozen['owner']
    uncertain = frozen['uncertain']
    changed = owner != original
    # For unchanged assignments the pre-refinement score preserves the original FP32 core threshold.
    soft = np.where(changed, frozen['soft'].astype(np.float32), original_soft).clip(0, 1)
    soft[owner < 0] = 0
    return {'dual': owner, 'soft_dual': soft, 'uncertain_dual': uncertain}, 'reused-v1'


def aggregate_frame_semantics(vertices,idx,cams,frames,visual,original,captured,frame_buffer,
                              depth_errors=None,limit=None):
    lookup=np.full(vertices,-1,np.int32)
    lookup[idx]=np.arange(len(idx),dtype=np.int32)
    all_pixel=torch.zeros((len(idx),512),device='cuda')
    all_matching=torch.zeros_like(all_pixel)
    accumulation=torch.zeros((len(idx),1024),device='cuda')
    odise_views=np.zeros(len(idx),np.int16)
    odise_hits=np.zeros(len(idx),np.int16)
    match_count=np.zeros(len(idx),np.int16)
    pixel_count=np.zeros(len(idx),np.int16)
    for camera in np.unique(cams):
        local=torch.zeros_like(all_pixel)
        matched=torch.zeros_like(all_pixel)
        has=np.zeros(len(idx),bool)
        counts=np.zeros(len(idx),bool)
        same=np.zeros(len(idx),bool)
        for j,frame in enumerate(frames):
            if frame.camera!=camera:
                continue
            _,points,pixel = captured[frame.name]
            if not np.array_equal(points,frame.points):
                raise ValueError('Per-view features use different point indices')
            if isinstance(pixel,int):
                frame_buffer.seek(pixel)
                pixel=torch.from_numpy(np.load(frame_buffer,allow_pickle=False))
            query=frame.pixel_query
            if depth_errors is not None:
                allowed=depth_errors[frame.name]<=limit
                if not allowed.any():
                    continue
                points,query=points[allowed],query[allowed]
                pixel=pixel[allowed]
            r=lookup[points]
            t=gpu(r).long()
            f=pixel.cuda().float()
            local.index_add_(0,t,f)
            counts[r]=True
            g=frame.query_group[query]
            linked=(g>=0)&(g==original[points])
            matched.index_add_(0,t[gpu(linked)],f[gpu(linked)])
            same[r[linked]]=True
            good=query>=0
            has[r[good]]=True
            odise_hits[r[good]]+=1
            obs=np.column_stack((visual[j],frame.embedding))
            accumulation.index_add_(0,t[gpu(good)],gpu(obs[query[good]]).float())
        odise_views+=has
        pixel_count+=counts
        match_count+=same
        all_pixel+=F.normalize(local,dim=1)
        all_matching+=F.normalize(matched,dim=1)
    del local,matched
    all_pixel=F.normalize(all_pixel,dim=1)
    use=gpu(match_count>=2)
    all_pixel[use]=F.normalize(all_pixel[use]+F.normalize(all_matching[use],dim=1),dim=1)
    pixel=all_pixel.half()
    del all_pixel,all_matching
    projected=accumulation.div_(gpu(odise_hits.clip(min=1)).float()[:,None]).half()
    del accumulation
    return pixel,projected,odise_hits>0,(match_count,odise_views,pixel_count)


def readout_evidence(mesh,truth,known,final,centroid,idx,pixel,projected,has_odise):
    owners=final['dual']
    core,good=source.core_means(pixel.cpu().numpy(),idx,owners,final['soft_dual'],known,
                                 final['uncertain_dual'],len(centroid))
    good &= (np.linalg.norm(core,axis=1)>.9) & (np.linalg.norm(centroid[:,:768],axis=1)>1e-6)
    reliable=known & ~final['uncertain_dual'] & (owners>=0) & good[owners.clip(min=0)]
    have=np.zeros(len(mesh),bool)
    have[idx]=has_odise
    return dict(strict=idx,pixel=pixel,groups=centroid,core=core,reliable=reliable,owner=owners,
              have_odise=have,odise_points=projected,truth=truth,xyz=mesh,
              known=known,uncertain=final['uncertain_dual'],soft=final['soft_dual'])


def v1_target(scene, models, thermal, frame_limit, frame_batch, frame_buffer=None, split='val',
              reuse_train_mask=False, semantic_depth_limits=(), expansion_hook=None,
              exact_v1_root=None, odise_cache=None, include_mesh_edges=False,
              mask_projection=None, association_hook=None, mask_hook=None, mask_only=False,
              validation_xyz=None, evidence_hook=None):
    if reuse_train_mask and (mask_only or mask_hook is not None or mask_projection is not None):
        raise ValueError('Mask experiments require regenerating the mask')
    directory=ROOT/'assets'/split/scene
    frozen=None
    if split=='val':
        mesh,_,faces=load_mesh(directory/f'{scene}_vh_clean_2.labels.ply')
        if validation_xyz is None:
            with np.load(ROOT/'val'/f'{scene}.npz',allow_pickle=False) as val:
                for key in ('coord','coord200'):
                    if key in val and not np.array_equal(mesh,val[key]):
                        raise ValueError('Official GT and mask coordinates differ')
                truth={n:val['truth'+n] for n in VOCABS}
        else:
            if not np.array_equal(mesh, validation_xyz):
                raise ValueError(f'{scene}: validation vertices differ from source mesh')
            truth = None
    elif split=='train':
        mask_root=ROOT if exact_v1_root is None else exact_v1_root
        with np.load(mask_root/'train'/f'{scene}.npz',allow_pickle=False) as train:
            xyz=train['coord']
            if reuse_train_mask:
                if frame_limit:
                    raise ValueError('Reusing the V1 training mask requires its full frame list')
                frozen={key:train[key] for key in ('owner','soft','known','uncertain','frames',
                                                   'group_clip','group_native')}
        for candidate in (directory/f'{scene}_vh_clean_2.ply', RAW/scene/f'{scene}_vh_clean_2.labels.ply'):
            if candidate.is_file():
                mesh,_,faces=load_mesh(candidate)
                if np.array_equal(mesh,xyz):
                    break
        else:
            raise ValueError(f'{scene}: no mesh matching the V1 train vertex order')
        truth=None
    else:
        raise ValueError(f'Unsupported split {split}')
    edges = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    edges=edges[edges[:,0]!=edges[:,1]]
    captured={}
    buffer_bytes=0
    mapped_field = None
    if mask_projection is not None:
        mapped_field = torch.zeros((len(mesh), 768), device='cuda')

    def keep_frame(name,camera,point,feature):
        nonlocal buffer_bytes
        if mapped_field is not None:
            start, step = 0, 8192
            while start < len(point):
                end = start + step
                try:
                    mapped = F.normalize(mask_projection(feature[start:end], 0), dim=1)
                    indices = gpu(point[start:end]).long()
                    mapped_field.index_add_(0, indices, mapped)
                except torch.cuda.OutOfMemoryError:
                    if step == 1:
                        raise
                    step //= 2
                else:
                    start = end
                    continue
                finally:
                    mapped = indices = None
                torch.cuda.empty_cache()
        if mask_only:
            return
        feature=feature.half().cpu()
        if frame_buffer is not None and buffer_bytes > 1024**3:
            offset=frame_buffer.tell()
            np.save(frame_buffer,feature.numpy())
            captured[name]=(camera,point,offset)
        else:
            captured[name]=(camera,point,feature)
            buffer_bytes+=feature.numel()*feature.element_size()
    depth_errors={}
    def keep_depth(name,camera,ids,strict,loose,errors,feature):
        if semantic_depth_limits and strict.any():
            depth_errors[name]=errors[strict]
        if expansion_hook is not None:
            expansion_hook(name,camera,ids,strict,loose,errors,feature)
    net,transform,encoder=models
    views,projects,visual,known,_,field,dense,retries=frame_inputs(
        scene,mesh,directory/f'{scene}.sens-header',frame_limit,net,transform,
        encoder,thermal,frame_batch=frame_batch,frame_hook=keep_frame if not mask_only or mask_projection else None,
        depth_hook=keep_depth if semantic_depth_limits or expansion_hook else None,odise_cache=odise_cache,
        mask_only=mask_only)
    del dense
    if not views or not known.any():
        raise ValueError('No shared valid observations')
    mesh_graph=graph_for(mesh,edges)
    anchors=[projected_anchors(v.masks,v.ids,mesh_graph) for v in views]
    if not any(len(x) for view in anchors for x in view):
        raise ValueError('No ODISE anchor with enough points')
    cams=np.array([p[2] for p in projects])
    mask_views = views
    if mask_projection is not None:
        mask_views = [
            replace(v, embeddings=F.normalize(mask_projection(gpu(v.embeddings), 2), dim=1).cpu().numpy())
            for v in views
        ]
    nodes,groups,masks,association=associate(mesh,mask_views,anchors,cams,use_all_points=exact_v1_root is not None)
    if association_hook is not None:
        association_hook(nodes, groups, [v.ids for v in views], association)
    original,soft,used,uncertain=baseline(masks,len(mesh))
    frames=refiner_frames(projects,views,nodes,groups)
    centroid=None if mask_only else np.column_stack((camera_mean(visual,groups,nodes,cams),
                              camera_mean([v.embeddings for v in views],groups,nodes,cams)))
    names=[v.name for v in views]
    final,shape_source=reuse_v1_shape(frozen,original,soft,known,centroid,names)
    refine_retries=0
    anchor_index=[(n.view,n.query) for n in nodes]
    threshold_vertices=0
    if final is not None:
        owner=final['dual']
        changed=(owner!=original)&known&~final['uncertain_dual']&(owner>=0)
        candidates=np.flatnonzero(changed & (frozen['soft']==np.float16(source.CORE)))
        threshold_vertices=len(candidates)
        if threshold_vertices:
            full_confidence,refine_retries=dual_confidence_at_vertices(
                mesh,original,soft,known,groups,anchor_index,frames,F.normalize(field,dim=1).half(),
                candidates,owner[candidates])
            if full_confidence is None or not np.array_equal(full_confidence.astype(np.float16),frozen['soft'][candidates]):
                final,shape_source=None,'replayed-cache-alignment'
            else:
                final['soft_dual'][candidates]=full_confidence
    if final is None:
        mask_frames = frames if mask_views is views else refiner_frames(projects,mask_views,nodes,groups)
        mask_field = field if mapped_field is None else mapped_field
        refined_field = F.normalize(mask_field,dim=1).half()
        final,refine_retries=refine_ownership(
            mesh,edges,known,original,soft,used,uncertain,groups,anchor_index,
            mask_frames,refined_field)
        if mask_hook is not None:
            mask_hook(mesh, edges, known, final, mask_frames, refined_field)
        del mask_frames, mask_field, refined_field
    if mask_only:
        return dict(coord=mesh, known=known, owner=final['dual'], soft=final['soft_dual'],
                    uncertain=final['uncertain_dual'], frames=names, mesh_edges=edges)
    del field, mapped_field
    owners=final['dual']

    idx=np.flatnonzero(known)
    pixel,projected,has_odise,camera_counts=aggregate_frame_semantics(
        len(mesh),idx,cams,frames,visual,original,captured,frame_buffer)
    data=readout_evidence(mesh,truth,known,final,centroid,idx,pixel,projected,has_odise)
    if evidence_hook is not None:
        evidence_hook(data, edges, frames, visual, captured, frame_buffer, camera_counts)
    if include_mesh_edges:
        data['mesh_edges']=edges
    if semantic_depth_limits:
        changed={}
        for limit in semantic_depth_limits:
            limited_known=np.zeros_like(known)
            for frame in frames:
                limited_known[frame.points[depth_errors[frame.name]<=limit]]=True
            if not limited_known.any():
                raise ValueError(f'{scene}: no strict visibility at {limit} m')
            visible_ids=np.flatnonzero(limited_known)
            limited_pixel,limited_projected,limited_has,counts=aggregate_frame_semantics(
                len(mesh),visible_ids,cams,frames,visual,original,captured,frame_buffer,
                depth_errors=depth_errors,limit=limit)
            readout=readout_evidence(mesh,truth,limited_known,final,centroid,visible_ids,limited_pixel,
                                    limited_projected,limited_has)
            readout.update(pixel=readout['pixel'].cpu(),odise_points=readout['odise_points'].cpu())
            changed[limit]=(readout,counts)
            del limited_pixel,limited_projected
        data['alternate_depth']=changed
    stats=dict(frames=names,reliable=int(data['reliable'].sum()),visible=len(idx),shape_source=shape_source,
               recovered_core_threshold_vertices=threshold_vertices,
               owner_sha256=sha256(owners.tobytes()).hexdigest(),
               shape_sha256=sha256(np.ascontiguousarray(final['soft_dual']).tobytes()).hexdigest(),
               frame_resolution_retries=retries,refine_oom=refine_retries)
    return data,captured,camera_counts,stats


def repeat_evidence(data,captured,bases,covariance,batch):
    idx=data['strict']
    eligible=data['reliable']
    groups=sorted({record[0] for record in captured.values()})
    fold={g:i%2 for i,g in enumerate(groups)}
    totals=[torch.zeros((len(idx),512),device='cuda') for _ in range(2)]
    seen=np.zeros((2,len(idx)),np.int16)
    for camera,points,x in captured.values():
        use=eligible[points]
        row=np.searchsorted(idx,points[use])
        k=fold[camera]
        totals[k].index_add_(0,gpu(row).long(),x[torch.from_numpy(use)].cuda().float())
        seen[k,row]+=1
    return summarize_splits(data,totals,seen,[],bases,covariance,batch)


def score_scene(data, views, models, repeats, emean, batch):
    bases,covariance,queries,native_queries,_=models
    matched, odise, pixel_views = views
    idx, owner, reliable = data['strict'], data['owner'], data['reliable']
    core = F.normalize(gpu(data['core']).float(),dim=1)
    region = gpu(data['groups']).float()
    in_mask=np.flatnonzero(reliable[idx])
    sorted_rows=in_mask[np.argsort(owner[idx[in_mask]],kind='stable')]
    blocks=np.split(sorted_rows,np.flatnonzero(np.diff(owner[idx[sorted_rows]]))+1)
    groups={owner[idx[r[0]]]:r for r in blocks if len(r)}
    clustered, cluster_stats=cluster_prototypes(F.normalize(data['pixel'].float(),dim=1),groups,emean,seed=411)
    totals={d:{n:{m:np.zeros((3,int(n)),np.int64) for m in ARMS} for n in VOCABS}
            for d in ('full_scene','shared_mask')}
    gains, gain_stats=neighbor_gains(data,xyz=data['xyz'])
    cluster_stats['neighbor']=gain_stats
    begin=0
    while begin<len(idx):
        sl=slice(begin,begin+batch)
        pts=idx[sl]
        g=gpu(owner[pts]).long()
        valid=gpu(reliable[pts])
        px=F.normalize(data['pixel'][sl].float(),dim=1)
        try:
            vec,(c,native),have=one_batch(
                region[g.clamp_min(0)],data['odise_points'][sl].float(),g>=0,gpu(data['have_odise'][pts]),
                gpu(matched[sl]),gpu(odise[sl]),bases,covariance,px,
                local_core=(core[g.clamp_min(0)],valid),pixel_views=gpu(pixel_views[sl]),
                repeat_evidence=tuple(gpu(repeats[key][sl]) for key in ('weight','control','score','repeat')))
            boosted,_,_=one_batch(
                region[g.clamp_min(0)],data['odise_points'][sl].float(),g>=0,gpu(data['have_odise'][pts]),
                gpu(matched[sl]),gpu(odise[sl]),bases,covariance,px,
                local_core=(core[g.clamp_min(0)],valid),pixel_views=gpu(pixel_views[sl]),
                odise_gains={'UniformODISE':.075*valid, **{k:gpu(gains[k][sl])
                             for k in ('NeighborGain','MeanNeighborGain')}})
            vec.update({k:boosted[k] for k in ('UniformODISE','NeighborGain','MeanNeighborGain')})
            vec.update(nudge_lseg(vec['Residual075'],px,{k:v[sl] for k,v in clustered.items()},bases,covariance))
            del vec['MatchedMean']
            current={}
            for n,q in queries.items():
                b,cb,nb=native_queries[n]
                odp=.65*standardize(c@cb.T)+.35*standardize(native@nb.T)
                current[n]={'LSeg':(px@b.T).argmax(1).short().cpu().numpy(),
                            'ODISE':odp.argmax(1).masked_fill(~have,-1).short().cpu().numpy(),
                            **{k:(x@q.T).argmax(1).short().cpu().numpy() for k,x in vec.items()}}
        except torch.cuda.OutOfMemoryError:
            if batch<=512:
                raise
            batch//=2
            torch.cuda.empty_cache()
            continue
        for n, variants in current.items():
            valid_label=data['truth'][n][pts]>=0
            for m,guess in variants.items():
                for d,use in (('full_scene',valid_label),('shared_mask',valid_label&reliable[pts])):
                    totals[d][n][m]+=confusion(guess,pts,data['truth'][n],int(n),use)
        begin+=batch
    for n in VOCABS:
        hist=np.bincount(data['truth'][n][data['truth'][n]>=0],minlength=int(n))
        for m in ARMS:
            totals['full_scene'][n][m][0]=hist
    return {d:{n:{m:a.tolist() for m,a in v.items()} for n,v in scope.items()}
            for d,scope in totals.items()},cluster_stats


def banks():
    with np.load(source.FULL/'eval-text-banks.npz',allow_pickle=False) as f:
        subsets={n:{'all':np.ones(int(n),bool)} for n in VOCABS}
        subsets['200'].update({k:f[k] for k in ('head','common','tail')})
    with np.load(source.FULL/'teacher-metrics/v2-joint-adapter-paired/projection.npz',allow_pickle=False) as f:
        basis=gpu(f['basis'])
        bases=[chunk.split((512,768,256),dim=0) for chunk in basis.split(1536,dim=0)]
        covariance=[tuple(gpu(f[f'cov_{i}_{j}']) for j in range(3)) for i in range(2)]
        q=gpu(f['query'])
        wide=q@basis.T
        queries={'20':q[:20],'200':q[20:]}
        native={'20':wide[:20,:1536].split((512,768,256),dim=1),
                '200':wide[20:,1536:].split((512,768,256),dim=1)}
    return bases,covariance,queries,native,subsets


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--scenes',type=int,default=48)
    p.add_argument('--frames',type=int,default=16)
    p.add_argument('--frame-batch',type=int,default=2)
    p.add_argument('--batch',type=int,default=8192)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    args.out.mkdir(parents=True,exist_ok=True)
    previous=json.loads((args.previous/'inside-mask-residual.json').read_text())
    old={s.split('_')[0] for s in previous['scenes']}
    chosen,reserve=scene_pool(old,args.frames,args.scenes)
    per=args.out/'scenes'
    per.mkdir(exist_ok=True)
    recipe=dict(selected=chosen,reserve=reserve,frames=args.frames,previous_rooms=sorted(old))
    manifest=args.out/'manifest.json'
    if manifest.is_file() and json.loads(manifest.read_text())!=recipe:
        raise ValueError('Resume arguments differ from the original sampling plan')
    save_json(manifest,recipe)
    print(f'{len(chosen)} new official rooms, max {args.frames} frames each',flush=True)
    sys.path.insert(0,str(args.previous))
    emean=import_module('reference.e_means_torch').Emeans
    warnings.filterwarnings('ignore',message='An output with one or more elements was resized')
    models=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
    text=banks()
    thermal=ThermalGuard()
    start=time.monotonic()
    results,failures={},{}
    for scene in chosen+reserve:
        path=per/f'{scene}.json'
        if path.is_file():
            record=json.loads(path.read_text())
        else:
            probe_start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            try:
                data,images,view_counts,stats=v1_target(scene,models,thermal,args.frames,args.frame_batch)
                repeats, repeat_stats=repeat_evidence(data,images,*text[:2],args.batch)
                del images
                counts, cluster=score_scene(data,view_counts,text,repeats,emean,args.batch)
                record=dict(counts=counts,details=dict(stats,repeat=repeat_stats,cluster=cluster,
                           seconds=time.monotonic()-probe_start,gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20))
                del data,repeats
            except (ValueError,OSError,RuntimeError) as error:
                record={'error':str(error)}
                print(f'{scene} failed: {error}',flush=True)
            save_json(path,record)
            release_idle_cuda_memory()
        if 'error' in record:
            failures[scene]=record['error']
        else:
            results[scene]=record
            print(f'{len(results)}/{args.scenes} {scene} {record["details"]["seconds"]:.1f}s',flush=True)
        if len(results)==args.scenes:
            break
    if not results:
        raise RuntimeError('No validation targets available')
    by_scene={k:x['counts'] for k,x in results.items()}
    summary=dict(scenes=list(results),failed=failures,config=recipe,counts_by_scene=by_scene,
                 metrics=summarize_counts(by_scene,text[-1],ARMS),
                 diagnostics={k:x['details'] for k,x in results.items()},seconds=time.monotonic()-start)
    save_json(args.out/'summary.json',summary)
    if len(results)!=args.scenes:
        raise RuntimeError(f'Only evaluated {len(results)} of {args.scenes} validation rooms')


if __name__=='__main__':
    main()
