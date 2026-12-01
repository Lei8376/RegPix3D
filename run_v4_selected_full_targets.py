"""Regenerate selected V4 ScanNet train targets and retire the superseded files."""

import argparse
import csv
import errno
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import numpy as np
import torch

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_odise_point_and_surface import SHARED_LOW_CONFIDENCE, point_variants, prepare_scene
from evaluate_v4_outside_A_semantics import apply_gray_completion
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from run_v4_full_targets import DEFAULT_ROOT, DEFAULT_V3, VOCABS, check_target, json_file, scene_metrics
from sonata_full_data import DATASET, ROOT, ThermalGuard, save_json, save_npz, split_lists
from sonata_teacher_readout import label_maps, metrics


GIB = 2**30
RECIPE = 'v4-selected-20261126-direct-odise-gray-shared037'
PREVIOUS_FILES = ('new-f3d.npy','new-meta.npz','ready.json')
MOUNTS = ('/data','/mnt/d','/mnt/c')


def build_plan(out, v3):
    file = out/'selected-plan.json'
    previous = json_file(out/'plan.json')
    scenes = split_lists()['train']
    if previous['scenes'] != scenes:
        raise ValueError('Previous V4 does not cover the official training manifest')
    adapter = v3/'inputs/joint-projection.npz'
    adapter_sha = sha256(adapter.read_bytes()).hexdigest()
    if adapter_sha != previous['calibration_sha256']:
        raise ValueError('The calibration differs from the evaluated V4 recipe')
    if file.exists():
        plan = json_file(file)
        if (plan['recipe'],plan['scenes'],plan['calibration_sha256']) != (RECIPE,scenes,adapter_sha):
            raise ValueError('Incompatible selected target manifest')
        return plan

    locations = {**previous['new_targets'],**previous['reused_targets']}
    roots = [Path(p) for p in previous['storage_roots']]
    if len({p.stat().st_dev for p in roots}) != len(roots):
        raise ValueError('The original target mounts are not all available')
    by_device = {}
    for root,reserve in zip(roots,previous['reserves_gib'],strict=True):
        selected = root.parent/'selected-targets'
        selected.mkdir(exist_ok=True)
        if root.stat().st_dev != selected.stat().st_dev:
            raise ValueError(f'Invalid selected target mount {selected}')
        by_device[root.stat().st_dev] = (selected,reserve)

    files = {}
    for scene in scenes:
        old = Path(locations[scene])
        if (out/'targets'/scene).resolve(strict=True) != old or old.name != scene or old.is_symlink():
            raise ValueError(f'{scene}: previous target ownership mismatch')
        for prerequisite in (v3/'geometry/train'/f'{scene}.npz',
                             ROOT/'assets/train'/scene/f'{scene}.sens-header',
                             DATASET/'scannet_2d'/scene,
                             DATASET.parent/'odise_features'/scene):
            if not prerequisite.exists():
                raise FileNotFoundError(prerequisite)
        target_root,reserve = by_device[old.stat().st_dev]
        if shutil.disk_usage(target_root).free < reserve*GIB+previous['counts'][scene]*3200:
            raise OSError(f'{target_root}: insufficient room for a rolling replacement')
        old_bytes = sum((old/name).stat().st_size for name in PREVIOUS_FILES)
        files[scene] = dict(old=str(old),selected=str(target_root/scene),vertices=previous['counts'][scene],
                            old_bytes=old_bytes,reserve_gib=reserve)
    verified = ['scene0579_00','scene0451_04','scene0264_00']
    largest = max(scenes,key=previous['counts'].get)
    order = list(dict.fromkeys([*verified,largest,*scenes]))
    plan = dict(recipe=RECIPE,split='official ScanNet train only',scenes=scenes,generation_order=order,
                files=files,calibration_sha256=adapter_sha,feature_width=768,target_dtype='float32',
                region_odise_share=.35,point_odise_share=.65,shared_low_confidence=SHARED_LOW_CONFIDENCE,
                gray_completion='same surface, mesh path, then spatial nearest')
    save_json(file,plan)
    return plan


def legacy_index(out):
    current = out/'targets'
    if current.is_symlink() or not current.exists():
        return out/'targets-before-selected'
    return current


def retire_previous(out, scene, entry):
    previous = legacy_index(out)/scene
    old,new = Path(entry['old']),Path(entry['selected'])
    if old.name != scene or new == old or new.is_symlink() or old.resolve() != old:
        raise ValueError(f'{scene}: unsafe target path')
    if previous.exists() or previous.is_symlink():
        if not previous.is_symlink() or str(previous.readlink()) not in (str(old),str(new)):
            raise ValueError(f'{scene}: unexpected previous index entry')
    previous.unlink(missing_ok=True)
    for file in PREVIOUS_FILES:
        (old/file).unlink(missing_ok=True)
    if old.is_dir() and not any(old.iterdir()):
        old.rmdir()
    if any((old/f).exists() or (old/f).is_symlink() for f in PREVIOUS_FILES):
        raise ValueError(f'{scene}: previous V4 files were not fully removed')


def publish_and_retire(out, scene, entry):
    current = out/'targets-selected'/scene
    new = Path(entry['selected'])
    if new.is_symlink():
        raise ValueError(f'{scene}: unsafe selected target path')
    if current.exists() or current.is_symlink():
        if not current.is_symlink() or str(current.readlink()) != str(new):
            raise ValueError(f'{scene}: unexpected selected index entry')
    else:
        replacement = current.with_name(f'.{scene}.selected')
        replacement.unlink(missing_ok=True)
        replacement.symlink_to(new,target_is_directory=True)
        replacement.replace(current)
    if current.resolve(strict=True) != new:
        raise ValueError(f'{scene}: selected target link failed verification')
    retire_previous(out,scene,entry)


def retire_all_previous(out, plan):
    record = out/'previous-targets-retirement.json'
    if record.exists():
        audit = json_file(record)
        if audit['recipe'] != RECIPE:
            raise ValueError('Retirement record belongs to a different target recipe')
        if audit['phase'] == 'completed':
            return
    else:
        original = json_file(out/'plan.json')
        old_roots = {**original['new_targets'],**original['reused_targets']}
        selected_paths = {e['selected'] for e in plan['files'].values()}
        if (set(old_roots) != set(plan['files']) or selected_paths.intersection(old_roots.values())
                or any(e['old'] != old_roots[s] for s,e in plan['files'].items())):
            raise ValueError('Old targets do not match the archived V4 manifest')
        remaining = 0
        bytes_to_remove = 0
        for scene,entry in plan['files'].items():
            old = Path(entry['old'])
            if old.name != scene or old.resolve() != old:
                raise ValueError(f'{scene}: unsafe previous target path')
            sizes = [(old/f).stat().st_size for f in PREVIOUS_FILES if (old/f).is_file()]
            remaining += bool(sizes)
            bytes_to_remove += sum(sizes)
        audit = dict(recipe=RECIPE,phase='retiring',old_scenes_before=remaining,
                     bytes_to_remove=bytes_to_remove,total=len(old_roots))
        save_json(record,audit)
    for scene,entry in plan['files'].items():
        retire_previous(out,scene,entry)
    save_json(record,dict(audit,phase='completed',old_v4_targets_remaining=0))
    print(json.dumps(dict(audit,phase='previous-v4-targets-deleted',old_v4_targets_remaining=0)),flush=True)


def activate_selected_index(out):
    active,selected = out/'targets',out/'targets-selected'
    if active.is_symlink():
        if active.resolve(strict=True)!=selected:
            raise ValueError('Unexpected active V4 index symlink')
        return
    if active.exists():
        if any(p.name.startswith('scene') for p in active.iterdir()):
            raise ValueError('The previous V4 index still contains scene links')
        active.rename(out/'targets-before-selected')
    pending = out/'.targets-active'
    pending.unlink(missing_ok=True)
    pending.symlink_to(selected,target_is_directory=True)
    pending.replace(active)


def persist_field(path, field):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.lib.format.write_array_header_1_0(stream,{'descr':np.dtype(np.float32).str,
                                                    'fortran_order':False,'shape':tuple(field.shape)})
        data_start=stream.tell()
        for start in range(0,len(field),32768):
            part = slice(start,start+32768)
            stream.write(memoryview(field[part].contiguous().cpu().numpy()))
        stream.flush()
        os.fsync(stream.fileno())
    if temp.stat().st_size != data_start+field.numel()*field.element_size():
        raise OSError(f'Truncated feature file {temp}')
    temp.replace(path)
    stored=np.load(path,mmap_mode='r',allow_pickle=False)
    spots=np.unique([0,len(field)//2,len(field)-1])
    np.testing.assert_array_equal(stored[spots],field[spots].cpu().numpy())


def generate_scene(scene, entry, v3, work, model, encoder, joint, thermal, batch):
    target = Path(entry['selected'])
    net,transform = model
    net.cuda();encoder.cuda()
    projection_start = monotonic()
    reductions = capture(scene,work,net,transform,encoder,thermal,
                         reference_geometry=v3/'geometry/train'/f'{scene}.npz',frame_batch=batch,prefetch_io=True)
    projection_seconds = monotonic()-projection_start
    net.cpu();encoder.cpu()
    torch.cuda.empty_cache()
    with np.load(v3/'geometry/train'/f'{scene}.npz',allow_pickle=False) as z:
        geom={k:z[k] for k in ('coord','color','normal')}
    fusion_start = monotonic()
    ctx=field=None
    for bank,chunk in (('cuda',4096),('cpu',2048),('cpu',1024)):
        try:
            ctx = prepare_scene(scene,work,joint,bank)
            _,field,archive,mixed,fallback = point_variants(ctx,joint,chunk,keep_base=False,fill_grey=False)
            filled,_,_ = apply_gray_completion(ctx,geom['normal'],field,archive)
            break
        except torch.cuda.OutOfMemoryError:
            if chunk==1024:
                raise
            print(f'{scene}: retrying with {chunk//2} points per block and the camera bank on CPU',flush=True)
        ctx=field=None
        gc.collect();torch.cuda.empty_cache()
    fusion_seconds=monotonic()-fusion_start
    np.testing.assert_array_equal(ctx['xyz'],geom['coord'])
    if field.shape != (entry['vertices'],768) or field.dtype != torch.float32:
        raise ValueError(f'{scene}: wrong selected feature layout')
    if any(not bool(torch.isfinite(r).all()&(r.norm(dim=1)>0).all()) for r in field.split(32768)):
        raise ValueError(f'{scene}: invalid selected feature values')
    low = ~ctx['visible'] | ~ctx['all_a']
    np.testing.assert_array_equal(archive['confidence'][low],np.float32(SHARED_LOW_CONFIDENCE))
    np.testing.assert_array_equal(archive['confidence'][archive['unresolved']],np.float32(.38))
    graph=ctx['graph'].tocoo()
    edges=np.column_stack((graph.row[graph.row<graph.col],graph.col[graph.row<graph.col])).astype(np.int32)
    target.mkdir(exist_ok=True)
    persist_field(target/'new-f3d.npy',field)
    save_npz(target/'new-meta.npz',compressed=True,**geom,edges=edges,confidence=archive['confidence'],
             unobserved=archive['unobserved'],conflict=archive['semantic_conflict'])
    with (target/'new-meta.npz').open('rb') as stream:
        os.fsync(stream.fileno())
    return dict(recipe=RECIPE,vertices=len(field),frames=len(ctx['frames']),bank_device=bank,
                indexed_proposals=True,prefetch_io=True,point_chunk=chunk,frame_batch=batch,
                frame_batch_reductions=reductions,projection_seconds=projection_seconds,
                fusion_seconds=fusion_seconds,
                direct=int(ctx['visible'].sum()),mixed_A=len(mixed),
                recovered_direct_odise=len(fallback),same_surface=len(filled),shared_low=int(low.sum()),
                peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)


def verify_counts(scene, result, reference):
    if scene not in reference:
        return False
    for n in VOCABS:
        np.testing.assert_array_equal(result['counts']['full'][n],reference[scene]['counts']['V4_selected'][n]['all'],
                                      err_msg=f'{scene}: readback differs from the frozen semantic recipe for ScanNet{n}')
    return True


def measure_all(out,v3,plan,scene_metrics_dir):
    folder=out/'teacher-metrics-selected'
    sizes = {n:{'all':np.ones(int(n),bool)} for n in VOCABS}
    with np.load(v3/'inputs/eval-text-banks.npz',allow_pickle=False) as z:
        sizes['200'].update({g:z[g] for g in ('head','common','tail')})
    sources = ('V4_selected','V3','V4_previous')
    counts = {s:{n:np.zeros((4,int(n)),np.int64) for n in VOCABS} for s in sources}
    rows = []
    for scene in plan['scenes']:
        selected=json_file(scene_metrics_dir/f'{scene}.json')
        previous=json_file(out/'teacher-metrics/scenes'/f'{scene}.json')
        third=json_file(v3/'teacher-metrics/train'/f'{scene}.json')
        row=dict(scene=scene,vertices=selected['vertices'],visible=selected['observed'])
        for s,from_scene in zip(sources,(selected['counts']['full'],third['counts'],previous['counts']['full']),strict=True):
            for n in VOCABS:
                values=np.asarray(from_scene[n])
                np.testing.assert_array_equal(values[0],selected['counts']['full'][n][0])
                counts[s][n]+=values
                for g,mask in sizes[n].items():
                    result=metrics(values,mask)
                    for name in ('mIoU','mAcc'):
                        row[f'{s}_{n}_{g}_{name}']=result[name]
        rows.append(row)
    csv_path=folder/'per-scene.csv'
    with csv_path.with_suffix('.part').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    csv_path.with_suffix('.part').replace(csv_path)
    result=dict(recipe=RECIPE,split='official ScanNet train, pseudo-target evaluation',scenes=len(rows),
                vertices=sum(row['vertices'] for row in rows),metrics={
        s:{n:{g:metrics(counts[s][n],mask) for g,mask in sizes[n].items()} for n in VOCABS} for s in sources})
    save_json(folder/'summary.json',result)
    return result


def scratch_order(out):
    paths=[out/'staging',Path('/mnt/d/sonata-v4/selected-staging'),Path('/mnt/c/sonata-v4/selected-staging')]
    for p in paths:
        p.mkdir(parents=True,exist_ok=True)
    return paths


def run(args):
    out,v3=args.out,args.v3
    state_path=out/'status.json'
    errors_file=out/'selected-errors.json'
    metrics_dir=out/'teacher-metrics-selected/final-scenes'
    plan=build_plan(out,v3)
    files=plan['files']
    total=len(files)
    retire_now=args.retire_previous_now or (out/'previous-targets-retirement.json').is_file()
    if retire_now:
        retire_all_previous(out,plan)
    done={}
    index=out/'targets-selected'
    index.mkdir(exist_ok=True)
    for scene,entry in files.items():
        dest=Path(entry['selected'])
        if (dest/'ready.json').is_file():
            row=check_target(dest,entry['vertices'])
            if row['recipe']!=RECIPE:
                raise ValueError(f'{scene}: staged target provenance is invalid')
            publish_and_retire(out,scene,entry)
            done[scene]=row
        else:
            link=legacy_index(out)/scene
            if not retire_now and (not link.is_symlink() or str(link.readlink())!=entry['old']):
                raise ValueError(f'{scene}: previous target cannot be verified')
    errors=json_file(errors_file) if errors_file.is_file() else {}
    for scene in done:
        errors.pop(scene,None)
    save_json(errors_file,errors)
    evaluated=0
    def update(phase,**flags):
        save_json(state_path,dict(recipe=RECIPE,phase=phase,total=total,completed=len(done),evaluated=evaluated,
                                  old_v4_targets_remaining=0 if retire_now else total-len(done),
                                  failed_scenes=len(errors),**flags))
    update('loading-teachers')
    scratch=scratch_order(out)
    joint=JointCalibration.from_file(v3/'inputs/joint-projection.npz')
    if len(done)<total:
        model=load_frozen_model()
        encoder=visual_encoder(Path('weights').resolve())
    thermal=ThermalGuard()
    for pass_number in (1,2):
        for scene in plan['generation_order']:
            if scene in done:
                continue
            entry=files[scene]
            target=Path(entry['selected'])
            if shutil.disk_usage(target.parent).free < entry['reserve_gib']*GIB+entry['vertices']*3200:
                raise OSError(f'{scene}: insufficient temporary room at {target.parent}')
            torch.cuda.reset_peak_memory_stats()
            started=monotonic()
            failure=None
            for staging in scratch:
                try:
                    update('generating',scene=scene,scratch=str(staging),pass_number=pass_number)
                    with tempfile.TemporaryDirectory(prefix=f'{scene}-selected-',dir=staging) as tmp:
                        row=generate_scene(scene,entry,v3,Path(tmp),model,encoder,joint,thermal,args.frame_batch)
                    row.update(seconds=monotonic()-started,path=str(target))
                    save_json(target/'ready.json',row)
                    with (target/'ready.json').open('rb') as stream:
                        os.fsync(stream.fileno())
                    check_target(target,entry['vertices'])
                    publish_and_retire(out,scene,entry)
                except (OSError,ValueError,AssertionError,torch.cuda.OutOfMemoryError) as error:
                    failure=dict(type=type(error).__name__,error=str(error),attempt=pass_number)
                    model[0].cpu();encoder.cpu()
                    gc.collect();torch.cuda.empty_cache()
                    if isinstance(error,OSError) and error.errno==errno.ENOSPC and staging!=scratch[-1]:
                        print(f'{scene}: switching scratch volumes after ENOSPC',flush=True)
                        continue
                    break
                else:
                    failure=None
                    done[scene]=row
                    errors.pop(scene,None)
                    save_json(index/'summary.json',done)
                    print(json.dumps(dict(scene=scene,completed=len(done),total=total,
                                          old_v4_retired=True,**row)),flush=True)
                    break
            if failure is not None:
                errors[scene]=failure
                print(scene,failure,flush=True)
            save_json(errors_file,errors)
            update('generating',scene=scene)
            torch.cuda.empty_cache()
        if len(done)==total:
            break
    if len(done)!=total:
        raise RuntimeError(f'{total-len(done)} scenes still require a retry; see {errors_file}')
    update('verifying-retirement')
    for scene,entry in files.items():
        publish_and_retire(out,scene,entry)
    save_json(index/'summary.json',done)
    activate_selected_index(out)
    historical={}
    for size in (16,32):
        historical.update(json_file(out/f'teacher-metrics/v4-selected-dense-holdout{size}.json')['by_scene'])
    maps=label_maps()
    for scene in plan['scenes']:
        target=Path(files[scene]['selected'])
        report=metrics_dir/f'{scene}.json'
        update('teacher-evaluation',scene=scene)
        if report.is_file():
            result=json_file(report)
            if (result.get('recipe'),result['scene'],result['vertices']) != (RECIPE,scene,files[scene]['vertices']):
                raise ValueError(f'{scene}: invalid final teacher evaluation checkpoint')
        else:
            thermal.check()
            result=scene_metrics(scene,target,v3/'geometry',joint,maps)
            result['recipe']=RECIPE
            result['reference_readback_verified']=verify_counts(scene,result,historical)
            save_json(report,result)
        evaluated+=1
    update('aggregating')
    result=measure_all(out,v3,plan,metrics_dir)
    update('completed',metrics=str(out/'teacher-metrics-selected/summary.json'),previous_targets_remaining=0,
           **thermal.summary())
    print(json.dumps(result),flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--v3',type=Path,default=DEFAULT_V3)
    p.add_argument('--frame-batch',type=int,default=4)
    p.add_argument('--retire-previous-now',action='store_true',
                   help='Delete all indexed old V4 target files before resuming generation')
    args=p.parse_args()
    if args.frame_batch<1:
        p.error('--frame-batch must be positive')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    for m in MOUNTS:
        if not Path(m).is_mount():
            raise OSError(f'Expected mount is unavailable: {m}')
    with (args.out/'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=args.out/'status.json'
        backup=args.out/'status-before-selected.json'
        if not backup.exists() and status.is_file():
            save_json(backup,json_file(status))
        try:
            run(args)
        except Exception as error:
            previous=json_file(status) if status.is_file() else {}
            save_json(status,dict(previous,recipe=RECIPE,phase='failed',last_phase=previous.get('phase'),error=str(error)))
            raise


if __name__=='__main__':
    main()
