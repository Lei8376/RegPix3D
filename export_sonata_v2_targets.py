"""Export the V1 soft mask and one 768-D ViewBase semantic target per train scene."""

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

import compare_v2_semantic_spaces as source
from evaluate_f3d_adapter_expand import point_mix_inputs
from evaluate_f3d_weight_evidence_broad import scene_inputs
from evaluate_v2_fused_targets import gpu
from evaluate_v2_visual_svd import confusion
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from sonata_full_data import ROOT, ThermalGuard, save_json, save_npz, split_lists
from sonata_teacher_readout import label_maps, train_ground_truth


POINT_LIMIT = 32768
VOCABS = ('20', '200')
SHAPE_FIELDS = ('coord', 'color', 'normal', 'owner', 'soft', 'known', 'uncertain', 'frames')
FEATURE_FIELDS = ('f3d_idx', 'f3d')
MIN_FREE = 8 * 2**30


def storage_needed(path):
    with zipfile.ZipFile(path) as z:
        geometry = sum(z.getinfo(f'{key}.npy').file_size for key in SHAPE_FIELDS)
    return geometry + POINT_LIMIT * (768 * 2 + 4) + 10240


def sample_rows(data, scene):
    vertices = data['strict']
    if len(vertices) <= POINT_LIMIT:
        return np.arange(len(vertices))
    rng = np.random.default_rng(int(scene[5:9])*100 + int(scene[-2:]))
    groups = data['owner'][vertices]
    active = np.flatnonzero(data['reliable'][vertices] & (groups >= 0))
    active = active[np.argsort(groups[active], kind='stable')]
    blocks = [x for x in np.split(active, np.flatnonzero(np.diff(groups[active]))+1) if len(x)]
    budget = min(16, POINT_LIMIT // max(1, len(blocks)))
    used = np.zeros(len(vertices), bool)
    for block in blocks:
        used[rng.choice(block, size=min(budget, len(block)), replace=False)] = True
    free = np.flatnonzero(~used)
    used[rng.choice(free, size=POINT_LIMIT-int(used.sum()), replace=False)] = True
    return np.flatnonzero(used)


def evaluate_scene(data, cameras, maps, queries, batch, rows):
    idx = data['strict']
    a, b, c = maps
    groups = gpu(data['groups']).float()
    core = F.normalize(gpu(data['core']).float(), dim=1)
    dense = {n: np.zeros((3, int(n)), np.int64) for n in VOCABS}
    stored = {n: np.zeros((3, int(n)), np.int64) for n in VOCABS}
    compiled = np.empty((len(rows), 768), np.float16)
    quantized_changes = {n: 0 for n in VOCABS}
    for begin in range(0, len(idx), batch):
        sl = slice(begin, begin+batch)
        vertices = idx[sl]
        x, oc, on, have, _ = point_mix_inputs(data, sl, groups, core)
        scale = (2.5 + 2.5*(gpu(cameras[1][sl]).float()/4).clamp(0, 1)) * have
        fused = x@a + scale[:, None]*(.65*(oc@b) + .35*(on@c))
        if not bool(torch.isfinite(fused).all()):
            raise ValueError('Nonfinite fused point features')
        left, right = np.searchsorted(rows, (begin, begin+batch))
        saved_rows = rows[left:right]-begin
        if len(saved_rows):
            selected = fused[gpu(saved_rows)].half()
            compiled[left:right] = selected.cpu().numpy()
        for n, text in queries.items():
            labels = (fused@text.T).argmax(1).short().cpu().numpy()
            gt = data['truth'][n]
            dense[n] += confusion(labels, vertices, gt, int(n), np.ones(len(vertices), bool))
            if len(saved_rows):
                stored_labels = (selected.float()@text.T).argmax(1).short().cpu().numpy()
                stored[n] += confusion(stored_labels, vertices[saved_rows], gt, int(n), None)
                quantized_changes[n] += int(np.count_nonzero(labels[saved_rows]!=stored_labels))
    for n in VOCABS:
        truth = data['truth'][n]
        dense[n][0] = np.bincount(truth[truth>=0], minlength=int(n))
        if len(rows):
            saved_gt = truth[idx[rows]]
            stored[n][0] = np.bincount(saved_gt[saved_gt>=0], minlength=int(n))
    return compiled, {n: dense[n].tolist() for n in VOCABS}, {n: stored[n].tolist() for n in VOCABS}, quantized_changes


def checked_shape(scene, data, meta, mask_root=ROOT):
    with np.load(mask_root/'train'/f'{scene}.npz', allow_pickle=False) as z:
        shape = {key: z[key] for key in SHAPE_FIELDS}
    for key in ('owner', 'known', 'uncertain'):
        if not np.array_equal(shape[key], data[key]):
            raise ValueError(f'{scene}: replay differs from the frozen V1 {key}')
    if shape['frames'].tolist() != meta['frames']:
        raise ValueError(f'{scene}: replay differs from the frozen V1 frame list')
    if not np.array_equal(shape['coord'], data['xyz']):
        raise ValueError(f'{scene}: replay vertex order differs from frozen V1')
    return shape


def merge_metrics(rows, subsets):
    result = {}
    for field in ('all_vertices', 'stored_f3d_vertices'):
        if field == 'stored_f3d_vertices' and not any(row['saved_points'] for row in rows):
            continue
        result[field] = {n: source.metrics(np.sum([row[field][n] for row in rows], axis=0), subsets[n])
                         for n in VOCABS}
    result['counts'] = {field: {n: np.sum([row[field][n] for row in rows], axis=0).tolist() for n in VOCABS}
                        for field in result.copy()}
    return result


@torch.inference_mode()
def execute(out, smoke_scenes):
    start = time.monotonic()
    splits = split_lists()
    train = splits['train'] if smoke_scenes is None else smoke_scenes
    if not set(train) <= set(splits['train']) or len(set(train)) != len(train):
        raise ValueError('Export must use a unique list of official train scenes')
    experiments = source.FULL/'teacher-metrics'
    previous = experiments/'v2-f3d-weight-evidence-scannet-only'
    selected = json.loads((previous/'selected-policy.json').read_text())
    weight_file = previous/selected['weights']
    digest = sha256(weight_file.read_bytes()).hexdigest()
    if digest != selected['weights_sha256'] or len(selected['anchor_names']) != 202:
        raise ValueError('Frozen ScanNet20/200 adapter differs from the validated weights')
    target = out/'pseudo-targets'/'train'
    target.mkdir(parents=True, exist_ok=True)
    metrics_dir = out/'teacher-metrics'
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(
        version='V2', fusion='ViewBase', adapter='ScanNetOnly', weights=str(weight_file), adapter_sha256=digest,
        vocabulary='ScanNet20 and ScanNet200', text_fit_names=selected['anchor_names'],
        feature_dim=768, f3d_dtype='float16', scene_point_limit=POINT_LIMIT,
        point_sampling='Reserve up to 16 reliable vertices per mask, then uniform deterministic fill over strict visibility.',
        odise_weight='0 with no ODISE evidence, otherwise 2.5 + 2.5 * min(distinct ODISE camera groups at point / 4, 1)',
        extra_size_gain=0, extra_cross_view_consistency_gain=0, lseg_local_residual=.75,
        mask='Original V1 owner, soft, known, uncertain, and vertex order', frame_limit=None,
        train_scenes=train, val_scenes=[], test_scenes=[], expected_fields=list(SHAPE_FIELDS+FEATURE_FIELDS),
    )
    plan_path = out/'export-plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Output already holds a different export configuration')
    save_json(plan_path, plan)
    todo = [s for s in train if not ((target/f'{s}.npz').is_file()
                                    and (metrics_dir/'train'/f'{s}.json').is_file())]
    estimate = sum(storage_needed(ROOT/'train'/f'{s}.npz') for s in todo)
    disk_free = shutil.disk_usage(out).free
    save_json(out/'storage.json', dict(free_bytes=disk_free, pending_bytes_upper_bound=estimate,
                                      required_scratch_reserve_bytes=MIN_FREE,
                                      estimated_free_after_bytes=disk_free-estimate))
    if disk_free < estimate+MIN_FREE:
        raise OSError(f'Insufficient disk for {len(todo)} pending scenes. Need {(estimate+MIN_FREE)/2**30:.2f} GiB, have {disk_free/2**30:.2f} GiB')
    print(f'{len(train)} train scenes, disk {disk_free/2**30:.2f} GiB free, {estimate/2**30:.2f} GiB pending at most', flush=True)
    with np.load(weight_file, allow_pickle=False) as z:
        maps = tuple(gpu(z[k]) for k in ('lseg','maskclip','odise_native'))
    with np.load(source.FULL/'eval-text-banks.npz', allow_pickle=False) as z:
        names=z['names20'].tolist()+z['names200'].tolist()
        subsets={n:{'all':np.ones(int(n),bool)} for n in VOCABS}
        subsets['200'].update({k:z[k] for k in ('head','common','tail')})
    if list(dict.fromkeys(names)) != selected['anchor_names']:
        raise ValueError('Frozen adapter and ScanNet evaluation text bank do not match')
    native, _, _ = source.build_banks(names, [])
    queries={'20':gpu(native[1][:20]), '200':gpu(native[1][20:])}
    models=(*load_frozen_model(),visual_encoder(Path('weights').resolve()))
    thermal=ThermalGuard()
    mappings=label_maps()
    done={'train':0,'val':0}
    totals={'train':len(train),'val':0}
    errors={}
    peak=0.
    status=out/'status.json'

    def update(phase):
        save_json(status,dict(phase=phase,done=done,total=totals,errors=errors,elapsed_seconds=time.monotonic()-start,
                              gpu_peak_allocated_mib=peak, free_bytes=shutil.disk_usage(out).free, **thermal.summary()))

    def produce(scene):
        dst=metrics_dir/'train'/f'{scene}.json'
        npz=target/f'{scene}.npz'
        if dst.is_file() and npz.is_file():
            cached=json.loads(dst.read_text())
            if cached['adapter_sha256']!=digest or cached['scene']!=scene or cached['split']!='train':
                raise ValueError(f'{scene}: output belongs to another export')
            if cached['output_size_bytes']!=npz.stat().st_size:
                raise ValueError(f'{scene}: target file size disagrees with committed metrics')
            return cached
        tick=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        data,cameras,meta=scene_inputs(scene,'train',True,models,thermal,out,reuse_train_mask=True)
        shape=checked_shape(scene,data,meta)
        data['truth'], gt_source=train_ground_truth(scene,ROOT,mappings)
        rows=sample_rows(data,scene)
        batch=8192
        while True:
            try:
                f3d, dense, sparse, float_changes=evaluate_scene(data,cameras,maps,queries,batch,rows)
            except torch.cuda.OutOfMemoryError:
                if batch<=512:
                    raise
                batch//=2
                torch.cuda.empty_cache()
            else:
                break
        ids=data['strict'][rows].astype(np.int32)
        if not len(ids) or not shape['known'][ids].all() or not np.isfinite(f3d).all():
            raise ValueError(f'{scene}: invalid f3d supervision on frozen vertex order')
        if shutil.disk_usage(out).free < MIN_FREE + f3d.nbytes:
            raise OSError('Disk fell below the export scratch reserve')
        save_npz(npz, **shape, f3d_idx=ids, f3d=f3d)
        result=dict(scene=scene,split='train',adapter_sha256=digest,gt_source=gt_source,
                    frames=meta['frames'],visible=len(data['strict']),all_vertices=dense,
                    stored_f3d_vertices=sparse,saved_points=len(rows),fp16_argmax_changes=float_changes,
                    owner_sha256=meta['owner_sha256'],shape_replay_exact=True,shape_source=meta['shape_source'],
                    recovered_core_threshold_vertices=meta['recovered_core_threshold_vertices'],
                    output_size_bytes=npz.stat().st_size,
                    seconds=time.monotonic()-tick,gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save_json(dst,result)
        return result

    update('export-train')
    rows={}
    for attempt in range(2):
        remaining=[s for s in train if s not in rows]
        for scene in remaining:
            try:
                record=produce(scene)
            except (ValueError, OSError, RuntimeError) as exc:
                errors[scene]=str(exc)
                print(f'train {scene} ERROR {exc}',flush=True)
                torch.cuda.empty_cache()
            else:
                rows[scene]=record
                done['train']=len(rows)
                errors.pop(scene,None)
                peak=max(peak,record['gpu_peak_mib'])
                print(f'train {len(rows)}/{len(train)} {scene} {len(record["frames"])} frames '
                      f'{record["saved_points"]} semantic points {record["seconds"]:.1f}s '
                      f'{record.get("shape_source", "replayed")}',flush=True)
            update('export-train')
        if len(rows)==len(train):
            break
    if len(rows)!=len(train):
        update('blocked')
        raise RuntimeError(f'train: {len(train)-len(rows)} missing scenes after retry')
    if {f.stem for f in target.glob('*.npz')}!=set(train):
        raise ValueError('Train export directory has unexpected scene IDs')
    fields={f'{k}.npy' for k in SHAPE_FIELDS+FEATURE_FIELDS}
    for scene in train:
        with zipfile.ZipFile(target/f'{scene}.npz') as product:
            if set(product.namelist())!=fields:
                raise ValueError(f'{scene}: unexpected training fields')
    save_json(out/'train-manifest.json',dict(split='official train',adapter_sha256=digest,
              scenes={s:dict(path=f'pseudo-targets/train/{s}.npz',visible=rows[s]['visible'],
                             semantic_points=rows[s]['saved_points'],owner_sha256=rows[s]['owner_sha256'])
                      for s in train}))
    merged=merge_metrics(list(rows.values()),subsets)
    merged.update(scenes=len(rows),saved_semantic_points=sum(r['saved_points'] for r in rows.values()),
                  strict_visible_points=sum(r['visible'] for r in rows.values()),
                  stored_bytes=sum(r.get('output_size_bytes',0) for r in rows.values()),
                  mask_source_counts=dict(Counter(r.get('shape_source','replayed') for r in rows.values())))
    save_json(metrics_dir/'train-summary.json',merged)
    update('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke-scenes',nargs='+')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with (args.out/'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.out,args.smoke_scenes)


if __name__=='__main__':
    main()
