"""Export one calibrated feature per point with shared spatial ODISE evidence and LSeg completion."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_f3d_adapter_expand import point_mix_inputs
from evaluate_f3d_calibrated_weights import COARSE, FINE, spatial_scores
from evaluate_f3d_semantic_visibility import BASE, Completion, JointCalibration
from evaluate_f3d_weight_evidence_broad import scene_inputs
from evaluate_v2_fused_targets import gpu
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from export_sonata_v2_targets import FEATURE_FIELDS, SHAPE_FIELDS, checked_shape
from sonata_full_data import ROOT, ThermalGuard, save_json, save_npz, split_lists
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth


VOCABS=('20','200')
MULTIPLIER=.5
PROJECTION=BASE/'teacher-metrics/v2-semantic-improvement-pilot/joint-projection.npz'
REFERENCE=BASE/'teacher-metrics/v2-joint-calibrated-weight-search'
COMPLETED_EXPORT=BASE/'calibrated-shared'
RANGES={'relative':np.inf,'7p5':.075,'10':.10,'15':.15}
POLICIES={
    'relative2': (('relative',2),),
    'near7p5': (('7p5',1),),
    'near10': (('10',1),),
    'relative2_plus_near10': (('relative',2),('10',1)),
    'near10_plus_relative2': (('10',1),('relative',2)),
    'relative2_plus_near15': (('relative',2),('15',1)),
    'relative1': (('relative',1),),
}


def storage_upper_bound(scene, points):
    with zipfile.ZipFile(ROOT/'train'/f'{scene}.npz') as archive:
        shape_bytes=sum(archive.getinfo(f'{key}.npy').file_size for key in SHAPE_FIELDS)
    return shape_bytes+points*(768*2+4)+10240


def calibrated_chunks(data, cameras, joint, batch, comparison='current'):
    ids=data['strict']
    groups=gpu(data['groups']).float()
    core=F.normalize(gpu(data['core']).float(),dim=1)
    signals=spatial_scores(data,cameras) if comparison!='fixed' else None
    if comparison=='current':
        multiplier=gpu(1.+MULTIPLIER*signals['joint'])[:,None]
        gain20=COARSE*multiplier
        gain200=FINE*multiplier
    elif comparison=='fixed':
        gain20,gain200=COARSE,FINE
    else:
        gain20=.45*gpu(1.-.5*signals['size'])[:,None]
        gain200=5.*gpu(1.+.75*signals['joint'])[:,None]
    for i in range(0,len(ids),batch):
        sl=slice(i,i+batch)
        x,oc,on,have,_=point_mix_inputs(data,sl,groups,core)
        pixel,o20,o200=joint.terms(x,oc,on,have)
        a,b=(gain20,gain200) if comparison=='fixed' else (gain20[sl],gain200[sl])
        yield ids[sl],pixel+a*o20+b*o200


def completion_chunks(completion, policy, joint, batch):
    used=np.zeros(len(completion.lookup),bool)
    for key,cameras in POLICIES[policy]:
        ids,pixel=completion.selected(key,cameras)
        take=~used[ids]
        ids=ids[take]
        used[ids]=True
        pixel=pixel[gpu(take)]
        for i in range(0,len(ids),batch):
            sl=slice(i,i+batch)
            yield ids[sl],joint.pixel_only(pixel[sl])


def score_chunks(chunks, y, joint, selected):
    all_counts={n:np.zeros((4,int(n)),np.int64) for n in VOCABS}
    stored={n:np.zeros((4,int(n)),np.int64) for n in VOCABS}
    changed={n:0 for n in VOCABS}
    saved=np.empty((len(selected),768),np.float16)
    captured=np.zeros(len(selected),bool)
    points=0
    for ids,vectors in chunks:
        if not torch.isfinite(vectors).all():
            raise ValueError('Nonfinite calibrated features')
        points+=len(ids)
        labels=joint.classify(vectors)
        for n,pred in labels.items():
            all_counts[n]+=np.stack(confusion(pred,y[n][ids],int(n)))
        if not len(selected):
            continue
        pos=np.searchsorted(selected,ids).clip(max=len(selected)-1)
        keep=selected[pos]==ids
        if not keep.any():
            continue
        encoded=vectors[gpu(keep)].half()
        saved[pos[keep]]=encoded.cpu().numpy()
        captured[pos[keep]]=True
        for n,pred in joint.classify(encoded.float()).items():
            stored[n]+=np.stack(confusion(pred,y[n][ids[keep]],int(n)))
            changed[n]+=int(np.count_nonzero(pred!=labels[n][keep]))
    if not captured.all() or not np.isfinite(saved).all():
        raise ValueError('Incomplete or nonfinite feature storage')
    return all_counts,stored,changed,saved,points


def metadata(joint_path):
    return dict(fusion='calibrated shared size and camera support',strict_depth_m=.05,
                baseline_odise_gain={'20':COARSE,'200':FINE},shared_multiplier='1 + 0.5 * centered_joint_evidence',
                mask='frozen V1 shape and visibility',feature_dim=768,fp16=True,
                query_basis_sha256=sha256(joint_path.read_bytes()).hexdigest(),
                split='official train',frame_limit=None)


def load_subsets():
    with np.load('/data/checkpoints/sonata-v1-full/eval-text-banks.npz',allow_pickle=False) as z:
        names={n:z['names'+n] for n in VOCABS}
        subsets={n:{'all':np.ones(int(n),bool)} for n in VOCABS}
        subsets['200'].update({k:z[k] for k in ('head','common','tail')})
    return names,subsets


def read_shape_and_evidence(scene,models,thermal,out,ranges,exact_v1_root=None,odise_cache=None):
    mask_root=ROOT if exact_v1_root is None else exact_v1_root
    with np.load(mask_root/'train'/f'{scene}.npz',allow_pickle=False) as z:
        completion=Completion(z['known'],ranges=ranges)
    data,cam,meta=scene_inputs(scene,'train',True,models,thermal,out,reuse_train_mask=True,
                               expansion_hook=completion.observe,exact_v1_root=exact_v1_root,odise_cache=odise_cache)
    if exact_v1_root is not None and meta['shape_source']!='reused-v1':
        raise ValueError(f'{scene}: could not reuse the validated all-point V1 mask')
    return data,cam,meta,checked_shape(scene,data,meta,mask_root),completion


def pool(rows,subsets):
    result={}
    for n in VOCABS:
        total=np.sum([row[n] for row in rows],axis=0)
        result[n]={k:metrics(total,m) for k,m in subsets[n].items()}
    return result


def full_gt(count,y):
    count=count.copy()
    count[0]=np.bincount(y[y>=0],minlength=len(count[0]))
    return count


def retry(function, size=8192):
    while True:
        try:
            return function(size)
        except torch.cuda.OutOfMemoryError:
            if size==1:
                raise
            size//=2
        torch.cuda.empty_cache()


def pilot(out,joint,models,thermal,lookup,subsets):
    old=json.loads((REFERENCE/'plan.json').read_text())
    groups={'choose16':old['cohorts']['tune24'][:16],'confirm12':old['cohorts']['fresh40'][:12]}
    save_json(out/'plan.json',dict(metadata(PROJECTION),cohorts=groups,policies=POLICIES))
    aggregate={}
    empty=np.empty(0,np.int32)
    for label,scans in groups.items():
        records=[]
        for scene in scans:
            path=out/'scenes'/f'{scene}.json'
            if path.is_file():
                row=json.loads(path.read_text())
            else:
                start=time.monotonic()
                data,cam,meta,_,completion=read_shape_and_evidence(scene,models,thermal,out,RANGES)
                truth,_=train_ground_truth(scene,ROOT,lookup)
                initial=retry(lambda batch:score_chunks(calibrated_chunks(data,cam,joint,batch),truth,joint,empty))[0]
                row={'strict':{n:full_gt(v,truth[n]).tolist() for n,v in initial.items()}}
                for policy in POLICIES:
                    extra=retry(lambda batch:score_chunks(completion_chunks(completion,policy,joint,batch),
                                                          truth,joint,empty))[0]
                    row[policy]={n:full_gt(initial[n]+extra[n],truth[n]).tolist() for n in VOCABS}
                save_json(path,row)
                print(f'{label} {scene} {len(meta["frames"])} frames {time.monotonic()-start:.1f}s',flush=True)
                del data,completion
            records.append(row)
        aggregate[label]={a:pool([r[a] for r in records],subsets) for a in ('strict',*POLICIES)}
        save_json(out/'summary.json',dict(membership=groups,metrics=aggregate))
    def overall(s):
        return sum(s[n]['all']['mIoU'] for n in VOCABS)/2
    base='relative2'
    candidate=max(POLICIES,key=lambda a:overall(aggregate['choose16'][a]))
    confirm=aggregate['confirm12']
    delta={n:confirm[candidate][n]['all']['mIoU']-confirm[base][n]['all']['mIoU'] for n in VOCABS}
    selected=candidate if all(v>=0. for v in delta.values()) else base
    order=dict(selected=selected, candidate=candidate, baseline=base,
               rule='maximize mean 20/200 mIoU on choose16, require nonnegative changes in both on confirm12',
               confirm_candidate_delta=delta,metrics=aggregate)
    save_json(out/'decision.json',order)
    print('Completion selected',selected,'after independent checks',delta,flush=True)


def export_scene(scene,out,policy,joint,models,thermal,lookup,digest,reference,compare=False,exact_v1_root=None,
                 odise_cache=None):
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    ranges={k:RANGES[k] for k,_ in POLICIES[policy]}
    data,cam,meta,shape,completion=read_shape_and_evidence(scene,models,thermal,out,ranges,exact_v1_root,odise_cache)
    y,source=train_ground_truth(scene,ROOT,lookup)
    strict_ids=data['strict'].astype(np.int32)
    extra_ids=np.unique(np.concatenate([completion.vertices[completion.eligible_rows(k,min_views)]
                                        for k,min_views in POLICIES[policy]])).astype(np.int32)
    primary=retry(lambda batch:score_chunks(calibrated_chunks(data,cam,joint,batch),y,joint,strict_ids))
    added=retry(lambda batch:score_chunks(completion_chunks(completion,policy,joint,batch),y,joint,extra_ids))
    ca,cs,change_a,fa,count_a=primary
    ea,es,change_e,fe,count_e=added
    indices=np.r_[strict_ids,extra_ids]
    order=np.argsort(indices)
    indices=indices[order]
    features=np.concatenate((fa,fe))[order]
    if not len(indices) or np.any(np.diff(indices)<=0) or len(features)!=len(indices):
        raise ValueError(f'{scene}: nonunique feature indices')
    if not np.array_equal(strict_ids,np.flatnonzero(shape['known'])) or shape['known'][extra_ids].any():
        raise ValueError(f'{scene}: unexpected completion support')
    if len(strict_ids)!=count_a or len(extra_ids)!=count_e:
        raise ValueError(f'{scene}: some accepted points have no saved feature')
    all_vertices={n:full_gt(ca[n]+ea[n],y[n]).tolist() for n in VOCABS}
    strict_only={n:full_gt(ca[n],y[n]).tolist() for n in VOCABS}
    if count_a!=reference['strict_visible'] or count_e!=reference['additional_visible']:
        raise ValueError(f'{scene}: uncapped export changed the validated visibility')
    for n in VOCABS:
        for field,counts in (('all_vertices',all_vertices),('strict_only',strict_only)):
            if any(counts[n][i]!=reference[field][n][i] for i in (0,3)):
                raise ValueError(f'{scene}: uncapped export changed the annotated evaluation domain')
    if exact_v1_root is None and (meta['owner_sha256']!=reference['owner_sha256']
                                 or all_vertices!=reference['all_vertices'] or strict_only!=reference['strict_only']):
        raise ValueError(f'{scene}: storage-only uncapping changed the validated mask or dense readout')
    comparisons={}
    if compare:
        for arm in ('fixed','separate'):
            alt,alt_saved,_,_,alt_visible=retry(lambda batch:score_chunks(
                calibrated_chunks(data,cam,joint,batch,arm),y,joint,strict_ids))
            if alt_visible!=count_a:
                raise ValueError(f'{scene}: comparison must keep identical strict visibility')
            comparisons[arm]={'all_vertices':{n:full_gt(alt[n]+ea[n],y[n]).tolist() for n in VOCABS},
                              'stored_f3d_vertices':{n:(alt_saved[n]+es[n]).tolist() for n in VOCABS}}
    dst=out/'pseudo-targets/train'/f'{scene}.npz'
    if shutil.disk_usage(out).free<storage_upper_bound(scene,len(indices)):
        raise OSError(f'{scene}: insufficient free space for atomic export')
    save_npz(dst,**shape,f3d_idx=indices,f3d=features)
    return dict(scene=scene,projection_sha256=digest,gt_source=source,frames=len(meta['frames']),
                shape_source=meta['shape_source'],owner_sha256=meta['owner_sha256'],
                all_vertices=all_vertices,strict_only=strict_only,
                stored_f3d_vertices={n:(cs[n]+es[n]).tolist() for n in VOCABS},
                fp16_argmax_changes={n:change_a[n]+change_e[n] for n in VOCABS},
                stored_points=len(indices),stored_extra=len(extra_ids),strict_visible=count_a,
                additional_visible=count_e,bytes=dst.stat().st_size,seconds=time.monotonic()-start,
                gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                **({'comparison':comparisons} if compare else {}))


def prepare_export(out,decision,scenes,reference,exact_v1_root=None,odise_cache=None):
    policy=json.loads(decision.read_text())['selected']
    if out.resolve()==reference.resolve():
        raise ValueError('The uncapped export needs a separate output directory')
    config=dict(metadata(PROJECTION),completion=policy,completion_spec=POLICIES[policy],
                strict_point_cap=None,additional_point_cap=None,train_scenes=scenes)
    config['completion_spec']=[list(x) for x in config['completion_spec']]
    baseline=json.loads((reference/'export-plan.json').read_text())
    for field in config.keys()-{'train_scenes','strict_point_cap','additional_point_cap'}:
        if baseline[field]!=config[field]:
            raise ValueError(f'Completed V2 used a different {field}')
    if not set(scenes)<=set(baseline['train_scenes']):
        raise ValueError('Some requested scenes are absent from the completed V2 export')
    if exact_v1_root is not None:
        missing=[s for s in scenes if not (exact_v1_root/'train'/f'{s}.npz').is_file()]
        if missing:
            raise ValueError(f'Missing {len(missing)} exact V1 masks, including {missing[0]}')
        config.update(mask='frozen all-point V1 shape and visibility',exact_v1_root=str(exact_v1_root.resolve()),
                      association_point_cap=None,contact_point_cap=None)
    if odise_cache is not None:
        config['odise_cache']=str(odise_cache.resolve())
    digest=config['query_basis_sha256']
    plan=out/'export-plan.json'
    if plan.exists() and json.loads(plan.read_text())!=config:
        raise ValueError('Output directory has a different export plan')
    save_json(plan,config)
    target=out/'pseudo-targets/train'
    meter=out/'teacher-metrics/train'
    rows={s:json.loads((reference/'teacher-metrics/train'/f'{s}.json').read_text()) for s in scenes}
    if any(row['scene']!=s or row['projection_sha256']!=digest for s,row in rows.items()):
        raise ValueError('Completed V2 scene metrics do not match the projection')
    pending=[s for s in scenes if not ((target/f'{s}.npz').is_file() and (meter/f'{s}.json').is_file())]
    free=shutil.disk_usage(out).free
    needed=sum(storage_upper_bound(s,rows[s]['strict_visible']+rows[s]['additional_visible']) for s in pending)
    save_json(out/'storage.json',dict(pending_scenes=len(pending),pending_bytes=needed,free_bytes=free))
    if free<needed:
        raise OSError(f'Insufficient disk. Free {free/2**30:.2f} GiB, pending {needed/2**30:.2f} GiB')
    print(f'{len(scenes)} train scenes, all accepted points, policy {policy}, free {free/2**30:.2f} GiB, at most {needed/2**30:.2f} GiB pending',flush=True)
    return policy,digest,rows


def export(out,scenes,joint,models,thermal,lookup,subsets,prepared,comparison_plan=None,exact_v1_root=None,
           odise_cache=None):
    policy,digest,reference=prepared
    target=out/'pseudo-targets/train'
    meter=out/'teacher-metrics/train'
    projection_copy=out/'joint-projection.npz'
    if not projection_copy.exists():
        shutil.copyfile(PROJECTION,projection_copy)
    if sha256(projection_copy.read_bytes()).hexdigest()!=digest:
        raise ValueError('Saved evaluation projection differs from the frozen projection')
    names,_=load_subsets()
    with np.load(projection_copy,allow_pickle=False) as z:
        arrays=dict(query20=z['query'][:20],query200=z['query'][20:],names20=names['20'],names200=names['200'])
    save_npz(out/'eval-text-banks.npz',**arrays)
    rows,errors={},{}
    started=time.monotonic()
    compare=[]
    if comparison_plan is not None:
        compare=json.loads(comparison_plan.read_text())['scenes']
        if len(compare)!=len(set(compare)) or not set(compare)<=set(scenes):
            raise ValueError('Comparison plan is outside the training manifest')
    scheduled=compare+[s for s in scenes if s not in compare]

    def write_status(phase):
        save_json(out/'status.json',dict(phase=phase,done=len(rows),total=len(scenes),errors=errors,
                                        free_bytes=shutil.disk_usage(out).free,seconds=time.monotonic()-started))
    write_status('export-train')
    for _ in range(2):
        for scene in (s for s in scheduled if s not in rows):
            f=meter/f'{scene}.json'
            t=target/f'{scene}.npz'
            try:
                if f.exists() and t.exists():
                    row=json.loads(f.read_text())
                    expected=reference[scene]
                    if (row['scene']!=scene or row['projection_sha256']!=digest or row['bytes']!=t.stat().st_size
                            or row['stored_extra']!=expected['additional_visible']
                            or row['stored_points']!=expected['strict_visible']+expected['additional_visible']):
                        raise ValueError(f'{scene}: committed target does not match manifest')
                else:
                    row=export_scene(scene,out,policy,joint,models,thermal,lookup,digest,reference[scene],
                                     compare=scene in compare,exact_v1_root=exact_v1_root,odise_cache=odise_cache)
                    save_json(f,row)
            except (ValueError,OSError,RuntimeError) as err:
                errors[scene]=str(err)
                print(scene,'ERROR',err,flush=True)
                torch.cuda.empty_cache()
            else:
                rows[scene]=row
                errors.pop(scene,None)
                print(f'{len(rows)}/{len(scenes)} {scene} {row["frames"]} frames +{row["additional_visible"]} visible '
                      f'{row["stored_extra"]} extra saved {row["seconds"]:.1f}s',flush=True)
            write_status('export-train')
        if len(rows)==len(scenes):
            break
    if errors or {f.stem for f in target.glob('*.npz')}!=set(scenes):
        write_status('blocked')
        raise RuntimeError('Train export set is incomplete')
    fields={f'{k}.npy' for k in SHAPE_FIELDS+FEATURE_FIELDS}
    for s in scenes:
        with zipfile.ZipFile(target/f'{s}.npz') as z:
            if set(z.namelist())!=fields:
                raise ValueError(f'{s}: wrong output format')
    names=('all_vertices','strict_only','stored_f3d_vertices')
    summary={k:pool([r[k] for r in rows.values()],subsets) for k in names}
    summary.update(scenes=len(rows),bytes=sum(r['bytes'] for r in rows.values()),
                   stored_points=sum(r['stored_points'] for r in rows.values()),
                   stored_extra=sum(r['stored_extra'] for r in rows.values()),
                   additional_visible=sum(r['additional_visible'] for r in rows.values()),
                   fp16_argmax_changes={n:sum(r['fp16_argmax_changes'][n] for r in rows.values()) for n in VOCABS},
                   gpu_peak_mib=max(r['gpu_peak_mib'] for r in rows.values()),thermals=thermal.summary(),
                   mask_source_counts=dict(Counter(r['shape_source'] for r in rows.values())))
    save_json(out/'teacher-metrics/train-summary.json',summary)
    save_json(out/'train-manifest.json',dict(split='official train',projection_sha256=digest,
              feature_dim=768, scenes={s:dict(path=f'pseudo-targets/train/{s}.npz',
              stored_points=rows[s]['stored_points'],stored_extra=rows[s]['stored_extra'],owner_sha256=rows[s]['owner_sha256'])
              for s in scenes}))
    write_status('complete')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--decision',type=Path)
    p.add_argument('--reference',type=Path,default=COMPLETED_EXPORT)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--exact-v1-root',type=Path,help='Read and reproduce the all-point V1 masks from this root.')
    source.add_argument('--storage-only',action='store_true',help='Control arm that reuses the original sampled V1 masks.')
    p.add_argument('--odise-cache',type=Path)
    p.add_argument('--smoke-scenes',nargs='+')
    p.add_argument('--comparison-plan',type=Path)
    args=p.parse_args()
    if not args.pilot and args.decision is None:
        p.error('export requires a confirmed completion decision')
    if not args.pilot and args.exact_v1_root is None and not args.storage_only:
        p.error('pass --exact-v1-root for end-to-end uncapped export, or --storage-only for the isolated control')
    if args.odise_cache is not None and (args.exact_v1_root is None or not args.smoke_scenes or args.pilot):
        p.error('an alternate ODISE cache requires matching exact V1 masks and explicit pilot scenes')
    scenes=args.smoke_scenes or split_lists()['train']
    if len(set(scenes))!=len(scenes) or not set(scenes)<=set(split_lists()['train']):
        p.error('only unique official train scenes are allowed')
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with (args.out/'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepared=None if args.pilot else prepare_export(args.out,args.decision,scenes,args.reference,
                                                        args.exact_v1_root,args.odise_cache)
        joint=JointCalibration.from_file(PROJECTION)
        models=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
        thermal=ThermalGuard()
        maps=label_maps()
        _,subsets=load_subsets()
        if args.pilot:
            pilot(args.out,joint,models,thermal,maps,subsets)
        else:
            export(args.out,scenes,joint,models,thermal,maps,subsets,prepared,args.comparison_plan,
                   args.exact_v1_root,args.odise_cache)


if __name__=='__main__':
    main()
