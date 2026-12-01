"""Compare visual evidence for weighting ODISE on fixed V1 masks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as source
from evaluate_f3d_adapter_expand import point_mix_inputs
from evaluate_f3d_expanded import v1_target
from evaluate_f3d_mask_size import CAP, SMALL, budgeted_bias, mask_weight_evidence
from evaluate_v2_fused_targets import gpu, load_scene
from evaluate_v2_fusion_policy import summarize_counts
from evaluate_v2_visual_svd import confusion
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from sonata_full_data import ThermalGuard, save_json, split_lists


ARMS = {
    'FlatBase': ('flat', 0.0),
    'ViewBase': ('uniform', 0.0),
    'Uniform075': ('uniform', .075),
    'Size075': ('size', .075),
    'Support075': ('support', .075),
    'Joint025': ('joint', .025),
    'Joint075': ('joint', .075),
    'Joint150': ('joint', .15),
}
VOCABS = ('20', '200')


def bonuses(data, cameras):
    rows, masks, count, size, support = mask_weight_evidence(data, cameras)
    ratios = {
        'uniform': np.ones(len(masks)),
        'size': 1 / (1 + (size / SMALL) ** 2),
        'support': .5 + .5 * support,
    }
    ratios['joint'] = ratios['size'] * ratios['support']
    by_arm = {}
    for arm, (method, boost) in ARMS.items():
        values = np.zeros(len(data['strict']), np.float32)
        if len(rows) and boost:
            gains = budgeted_bias(ratios[method], count, boost)
            if not np.isclose(np.average(gains, weights=count), boost, atol=1e-7):
                raise ValueError(f'{arm} failed the shared weight budget')
            groups = np.zeros(len(data['groups']), np.float32)
            groups[masks] = gains
            values[rows] = groups[data['owner'][data['strict'][rows]]]
        by_arm[arm] = values
    return by_arm, rows, size, count, support


def score(data, cam, adapter, queries, batch):
    idx = data['strict']
    by_arm, rows, size, count, support = bonuses(data, cam)
    enabled = (data['owner'][idx] >= 0) | data['have_odise'][idx]
    flat_weight = float((2.5 + 2.5 * (gpu(cam[1][enabled]).float() / 4).clamp(0, 1)).mean()) if enabled.any() else 0.
    groups = gpu(data['groups']).float()
    core = F.normalize(gpu(data['core']).float(), dim=1)
    a, b, c = adapter
    totals = {domain: {n: {arm: np.zeros((3, int(n)), np.int64) for arm in ARMS}
                       for n in VOCABS} for domain in ('full_scene', 'shared_mask')}
    changes = {n: {arm: 0 for arm in ARMS} for n in VOCABS}
    for start in range(0, len(idx), batch):
        sl = slice(start, start + batch)
        vertices = idx[sl]
        x, oc, on, have, _ = point_mix_inputs(data, sl, groups, core)
        pixel = x @ a
        region = .65 * (oc @ b) + .35 * (on @ c)
        g = 2.5 + 2.5 * (gpu(cam[1][sl]).float() / 4).clamp(0, 1)
        labels = {n: {} for n in VOCABS}
        shared = data['reliable'][vertices]
        all_points = np.ones(len(vertices), bool)
        for arm, (method, _) in ARMS.items():
            weight = flat_weight * have if method == 'flat' else (g * (1 + gpu(by_arm[arm][sl]))) * have
            fused = pixel + weight[:, None] * region
            for n, text in queries.items():
                pred = (fused @ text.T).argmax(1).short().cpu().numpy()
                labels[n][arm] = pred
                for scope, valid in (('full_scene', all_points), ('shared_mask', shared)):
                    totals[scope][n][arm] += confusion(pred, vertices, data['truth'][n], int(n), valid)
        for n in VOCABS:
            for arm in ARMS:
                changes[n][arm] += int(np.count_nonzero(labels[n][arm] != labels[n]['ViewBase']))
    for n in VOCABS:
        gt = data['truth'][n]
        hist = np.bincount(gt[gt >= 0], minlength=int(n))
        for arm in ARMS:
            totals['full_scene'][n][arm][0] = hist
    stats = dict(visible=len(idx), reliable_points=len(rows), mask_count=len(size),
                 flat_weight=flat_weight, small_mask_points=int(count[size < SMALL].sum()),
                 matched_support_mean=float(np.average(support, weights=count)) if len(count) else None,
                 labels_changed_from_view_base=changes)
    return {scope: {n: {a: v.tolist() for a, v in values.items()} for n, values in vocab.items()}
            for scope, vocab in totals.items()}, stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--frame-batch', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = time.monotonic()
    metrics = source.FULL / 'teacher-metrics'
    earlier = metrics / 'v2-f3d-adapter-expand'
    later = metrics / 'v2-f3d-adapter-extension'
    comparison = json.loads((later / 'comparison.json').read_text())
    cohorts = {name: comparison['official_val'][name]['scenes']
               for name in ('new48', 'expanded48', 'unseen_room21', 'archive25')}
    entries = [(scene, cohort) for cohort, scenes in cohorts.items() for scene in scenes]
    if len({scene.split('_')[0] for scene, _ in entries}) != len(entries):
        raise ValueError('Duplicate validation room')
    if not {scene for scene, _ in entries} <= set(split_lists()['val']):
        raise ValueError('Weight selection is restricted to official validation')
    archive = {p.stem: (p, suffix, geom) for suffix, geom in source.COHORTS
               for p in (source.ARCHIVE / f'full-view-refined-readout{suffix}' / 'targets').glob('*.npz')}
    adapter_path = earlier / 'adapters.npz'
    digest = sha256(adapter_path.read_bytes()).hexdigest()
    if digest != comparison['frozen_adapters_sha256']:
        raise ValueError('Frozen adapters differ from the vocabulary comparison')
    with np.load(adapter_path, allow_pickle=False) as z:
        adapter = tuple(gpu(z[f'ScanNetOnly_{i}']) for i in range(3))
    with np.load(source.FULL / 'eval-text-banks.npz', allow_pickle=False) as z:
        names = z['names20'].tolist() + z['names200'].tolist()
        subsets = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
        subsets['200'].update({k: z[k] for k in ('head', 'common', 'tail')})
    config = dict(adapter='ScanNetOnly', adapter_archive=str(adapter_path), sha256=digest,
                  anchor_names=list(dict.fromkeys(names)), space='CLIP ViT-L/14-336, 768D',
                  ablation=ARMS, cohorts=cohorts, split='official val', frame_cap_non_archive=16,
                  local_LSeg_residual=.75, size_scale_m=SMALL, maximum_extra_multiplier=CAP)
    work = args.out / 'scenes'
    work.mkdir(parents=True, exist_ok=True)
    save_json(args.out / 'config.json', config)
    native, _, _ = source.build_banks(names, [])
    queries = {'20': gpu(native[1][:20]), '200': gpu(native[1][20:])}
    thermal = ThermalGuard()
    models = (*load_frozen_model(), visual_encoder(Path('weights').resolve()))
    records = {}
    for scene, cohort in entries:
        path = work / f'{scene}.json'
        reference_dir = earlier if cohort in ('archive25', 'expanded48') else later
        reference = json.loads((reference_dir / 'scenes' / f'{scene}.json').read_text())
        if path.is_file():
            out = json.loads(path.read_text())
            if out['cohort'] != cohort or out['adapter_sha256'] != digest:
                raise ValueError(f'{scene}: stale cached output')
        else:
            torch.cuda.reset_peak_memory_stats()
            if cohort == 'archive25':
                target, suffix, geom = archive[scene]
                data = load_scene(target, suffix, geom)
                with np.load(source.ARCHIVE / 'inputs' / geom / f'{scene}_geometry.npz') as z:
                    data['xyz'] = z['xyz']
                with np.load(target, allow_pickle=False) as z:
                    cameras = tuple(z[k][data['strict']] for k in ('matched_cameras', 'odise_cameras', 'pixel_cameras'))
                shape = {}
            else:
                data, captured, cameras, shape = v1_target(scene, models, thermal, 16, args.frame_batch)
                del captured
            if shape != reference['mask']:
                for k in ('frames', 'owner_sha256', 'shape_sha256'):
                    if shape[k] != reference['mask'][k]:
                        raise ValueError(f'{scene}: changed shared shape or frames ({k})')
            batch = args.batch
            while True:
                try:
                    counts, stats = score(data, cameras, adapter, queries, batch)
                except torch.cuda.OutOfMemoryError:
                    if batch <= 512:
                        raise
                    batch //= 2
                    torch.cuda.empty_cache()
                else:
                    break
            out = dict(counts=counts, stats=stats, cohort=cohort, adapter_sha256=digest, shape=shape,
                       gpu_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
            del data
        for domain, values in out['counts'].items():
            for n, terms in values.items():
                if terms['Joint075'] != reference['counts'][domain][n]['ScanNetOnly']:
                    raise ValueError(f'{scene}: reference Joint075 differs in {domain}/{n}')
        if not path.exists():
            save_json(path, out)
        records[scene] = out
        print(f'{len(records)}/{len(entries)} {cohort} {scene} verified', flush=True)
    groups = dict(cohorts, fit96=cohorts['new48'] + cohorts['expanded48'])
    result = {group: summarize_counts({s: records[s]['counts'] for s in scenes}, subsets, ARMS)
              for group, scenes in groups.items()}
    save_json(args.out / 'summary.json', dict(metrics=result, cohorts=groups, seconds=time.monotonic() - start,
                                              gpu_peak_mib=max(r['gpu_peak_mib'] for r in records.values()),
                                              thermals=thermal.summary()))


if __name__ == '__main__':
    main()
