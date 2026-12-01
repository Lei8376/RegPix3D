"""Export full-precision train point targets with one scene of staging at a time."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from build_sonata_v1_data import RAW, frame_inputs, load_mesh
from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_all_view_anchors import SceneAnchors, dump_regions, region_arrays
from evaluate_v4_point_or_b import point_field, prepare_point_context
from evaluate_v4_threshold_sweep import load_scene
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_confidence_targets import write_array
from sonata_full_data import ROOT, ThermalGuard, save_json, save_npz, split_lists


def train_mesh_candidates(scene):
    return (ROOT/'assets/train'/scene/f'{scene}_vh_clean_2.ply',
            RAW/scene/f'{scene}_vh_clean_2.labels.ply')


def capture(scene, base, net, transform, encoder, thermal, *, reference_geometry=None, frame_batch=1,
            prefetch_io=False, split='train', vertices_only=False):
    evidence=base/'evidence'/scene
    evidence.mkdir(parents=True)
    visual=base/'maskclip'
    visual.mkdir()
    source=ROOT/'assets'/split/scene
    filename=f'{scene}_vh_clean_2' + ('.ply' if split == 'train' else '.labels.ply')
    if vertices_only:
        if reference_geometry is None:
            raise ValueError('Vertex-only projection requires archived ScanNet coordinates')
        with np.load(reference_geometry, allow_pickle=False) as archive:
            xyz = archive['coord']
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0 or not np.isfinite(xyz).all():
            raise ValueError(f'{scene}: invalid archived ScanNet vertices')
        np.savez(evidence/'mesh.npz', xyz=xyz)
    elif reference_geometry is None:
        xyz,_,faces=load_mesh(source/filename)
    else:
        with np.load(reference_geometry,allow_pickle=False) as archive:
            coord=archive['coord']
        failures=[]
        candidates=train_mesh_candidates(scene) if split == 'train' else (source/filename,)
        for path in candidates:
            if path.is_file():
                try:
                    xyz,_,faces=load_mesh(path)
                except ValueError as error:
                    failures.append(str(error))
                    continue
                if np.array_equal(xyz,coord):
                    break
                failures.append(f'{path} has different vertex order')
        else:
            raise ValueError(f'{scene}: no mesh matches the archived geometry. {failures}')
    if not vertices_only:
        np.savez(evidence/'mesh.npz',xyz=xyz,faces=faces)
    projected={}

    with (ThreadPoolExecutor(max_workers=1) if prefetch_io else nullcontext()) as writer:
        pending=deque()
        pending_bytes=0

        def store(frame,camera,ids,features):
            nonlocal pending_bytes
            path=evidence/f'pixel-{frame}.npy'
            if writer is None:
                np.save(path,features.half().cpu().numpy())
            else:
                size=features.numel()*2
                while pending and (len(pending)>=4 or pending_bytes+size>128*2**20):
                    old_size,future=pending.popleft()
                    future.result()
                    pending_bytes-=old_size
                array=features.half().cpu().numpy()
                pending.append((size,writer.submit(np.save,path,array)))
                pending_bytes+=size
            projected[frame]=ids

        views,projects,region_vectors,seen,_,_,_,retries=frame_inputs(
            scene,xyz,source/f'{scene}.sens-header',None,net,transform,encoder,thermal,
            frame_batch=frame_batch,frame_hook=store,mask_only=True,prefetch_lseg=prefetch_io,
        )
        for _,future in pending:
            future.result()
    records=[]
    for view,(uv,_,camera),clip in zip(views,projects,region_vectors,strict=True):
        np.testing.assert_array_equal(view.ids,projected[view.name])
        np.savez_compressed(evidence/f'mask-{view.name}.npz',ids=view.ids,uv=uv,
                            masks=view.masks,embedding=view.embeddings)
        np.savez_compressed(visual/f'{scene}_{view.name}.npz',maskclip=clip.astype(np.float16))
        records.append(dict(id=view.name,camera=camera,masks=len(view.masks)))
    save_json(evidence/'capture.json',dict(scene=scene,split=split,frames=records,
                                          vertices=len(xyz),visible=int(seen.sum())))
    return retries


def make_target(scene, base, target, v3, joint, *, reuse_evidence=False, indexed_proposals=False,
                bank_device='cuda', prefetch_io=False):
    evidence,meta,xyz,frames,_,seen=load_scene(base/'evidence',scene,dict(anchor_seed=374,anchors=1))
    if meta['split']!='train':
        raise ValueError(f'{scene}: unexpected split')
    anchors=SceneAnchors(evidence,xyz,frames,indexed=reuse_evidence,indexed_proposals=indexed_proposals,
                         bank_device=bank_device,prefetch_io=prefetch_io)
    regions,_=anchors.schedule(first_only=False)
    kwargs={}
    if reuse_evidence:
        pooled,have=anchors.banks[2:]
        # Keep only the aggregated state after A has consumed the dense bank.
        kwargs=dict(prepared=(meta,frames,region_arrays(regions,anchors,False,seen),anchors.point_masks),
                    geometry=(xyz,anchors.graph),pixel_stats=(pooled,have))
        del pooled,have
    else:
        folder=base/scene/'all_views'
        folder.mkdir(parents=True,exist_ok=True)
        dump_regions(folder/'predictions.npz',regions,anchors,None,seen)
    del anchors,regions
    torch.cuda.empty_cache()
    context=prepare_point_context(scene,base,evidence,joint,**kwargs)
    del kwargs
    field,confidence,_,_=point_field(context,joint)
    n=len(xyz)
    if (field.shape!=(n,768) or field.dtype!=torch.float32
            or any(not torch.isfinite(rows).all() or (rows.norm(dim=1)<=0).any()
                   for rows in field.split(32768))):
        raise ValueError(f'{scene}: invalid point semantics')
    np.testing.assert_array_equal(confidence['feature_vertices'],np.arange(n))
    np.testing.assert_array_equal(xyz,context['xyz'])
    with np.load(v3/'geometry/train'/f'{scene}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(xyz,z['coord'])
        geom={key:z[key] for key in ('coord','color','normal')}
    graph=context['graph'].tocoo()
    u=graph.row<graph.col
    edges=np.column_stack((graph.row[u],graph.col[u])).astype(np.int32)
    target.mkdir(parents=True,exist_ok=True)
    write_array(target/'new-f3d.npy',field.cpu().numpy())
    save_npz(target/'new-meta.npz',compressed=True,**geom,edges=edges,confidence=confidence['confidence'],
             unobserved=confidence['unobserved'],conflict=confidence['semantic_conflict'])
    return dict(vertices=n,frames=len(frames),edges=len(edges),
                direct=int((~confidence['unobserved']).sum()),
                high_confidence=int((confidence['confidence']>=.72).sum()),
                low_confidence=int((confidence['confidence']<.40).sum()))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--existing-targets',type=Path,required=True)
    p.add_argument('--v3',type=Path,default=Path('/data/datasets/sonata-v3'))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan=json.loads(args.plan.read_text())
    train=plan['train']; existing=plan['reused_train']; fresh=plan['new_train']
    if (not set(train)<=set(split_lists()['train']) or set(existing)&set(fresh)
            or set(existing)|set(fresh)!=set(train)):
        raise ValueError('Training set or source manifest is inconsistent')
    args.scratch.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    report={}
    for s in existing:
        prior=(args.existing_targets/s).resolve()
        if not (prior/'ready.json').is_file():
            raise FileNotFoundError(f'{s}: missing trusted prior target')
        dest=args.out/s
        if not dest.exists():
            dest.symlink_to(prior,target_is_directory=True)
        if dest.resolve()!=prior:
            raise ValueError(f'{s}: prior target link mismatch')
        report[s]=dict(json.loads((prior/'ready.json').read_text()),reused=True)
    for name in fresh:
        ready=args.out/name/'ready.json'
        if ready.is_file():
            report[name]=json.loads(ready.read_text())
    save_json(args.out/'summary.json',report)
    pending=sorted(set(fresh)-set(report),key=lambda v:(plan['vertex_counts'][v],v))
    if not pending:
        return
    net,transform=load_frozen_model()
    encoder=visual_encoder(Path('weights').resolve())
    joint=JointCalibration.from_file(args.v3/'inputs/joint-projection.npz')
    thermal=ThermalGuard()
    for scene in pending:
        started=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        net.cuda()
        encoder.cuda()
        with tempfile.TemporaryDirectory(prefix=f'{scene}-',dir=args.scratch) as stage:
            work=Path(stage)
            capture(scene,work,net,transform,encoder,thermal)
            capture_time=time.monotonic()-started
            net.cpu()
            encoder.cpu()
            torch.cuda.empty_cache()
            row=make_target(scene,work,args.out/scene,args.v3,joint)
        torch.cuda.empty_cache()
        report[scene]=dict(row,reused=False,capture_seconds=capture_time,
                           seconds=time.monotonic()-started,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
        save_json(args.out/scene/'ready.json',report[scene])
        save_json(args.out/'summary.json',report)
        print(len(report),len(train),scene,report[scene],flush=True)


if __name__=='__main__':
    main()
