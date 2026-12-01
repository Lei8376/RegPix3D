"""Replay the locked dense V4 recipe on previously unused ScanNet training rooms."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from time import monotonic

import numpy as np
import torch

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_odise_point_and_surface import point_variants, prepare_scene
from evaluate_v4_outside_A_semantics import apply_gray_completion
from evaluate_v4_view_semantics import V3, V4, VOCABS, readout
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from sonata_full_data import ThermalGuard, save_json, split_lists
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth
from sweep_v4_point_confidence_weights import projection_carriers


SEED = 'locked-dense-odise-lseg-v4-holdout-01'
N_SCENES = 16
ARMS = ('V3','V4_original','V4_calibrated_base','V4_selected','V4_selected_no_surface')
SCENE = re.compile(r'\bscene(\d{4})_\d\d\b')


def locked_cohort(root, output, seed=SEED, count=N_SCENES):
    used_reports = [p for p in sorted(root.glob('*.json'))
                    if p != output and p.name != 'summary.json']
    pilot_rooms = {r for p in used_reports for r in SCENE.findall(p.read_text())}
    plan = json.loads((V4/'plan.json').read_bytes())
    candidates = set(plan['new_targets']) & set(split_lists()['train'])
    available = [s for s in candidates if SCENE.fullmatch(s)[1] not in pilot_rooms
                 and (V4/'targets'/s/'ready.json').is_file()
                 and (root/'scenes'/f'{s}.json').is_file()
                 and (V3/'teacher-metrics/train'/f'{s}.json').is_file()]
    selected = {}
    for scene in sorted(available,key=lambda s:sha256(f'{seed}/{s}'.encode()).digest()):
        selected.setdefault(SCENE.fullmatch(scene)[1],scene)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError('Insufficient unused official training rooms')
    return list(selected.values()), [p.name for p in used_reports], len(pilot_rooms)


def score_labels(pred, truth, axes):
    return {n:{name:np.stack(confusion(pred[n][mask],truth[n][mask],int(n))).tolist()
               for name,mask in axes.items()} for n in VOCABS}


def scene_trial(scene, models, encoder, joint, thermal, truth, bank_device, batch, chunk):
    with np.load(V4/'targets'/scene/'new-meta.npz',allow_pickle=False) as z:
        visible, normals = ~z['unobserved'], z['normal']
    net, transform = models
    with tempfile.TemporaryDirectory(prefix='v4-selected-holdout-',dir=V4/'staging') as work:
        capture(scene,Path(work),net.cuda(),transform,encoder.cuda(),thermal,
                reference_geometry=V3/'geometry/train'/f'{scene}.npz',frame_batch=batch,prefetch_io=True)
        net.cpu(); encoder.cpu()
        torch.cuda.empty_cache()
        ctx = prepare_scene(scene,Path(work),joint,bank_device)
        np.testing.assert_array_equal(ctx['visible'],visible)
        base, selected, archive, mix, fallback = point_variants(ctx,joint,chunk)
    grey = ~visible
    carrier = projection_carriers(ctx['xyz'],ctx['graph'],visible)
    base[grey] = base[carrier[grey]]
    selected[grey] = selected[carrier[grey]]
    uncovered_visible = visible & ~ctx['all_a']
    high = visible & (archive['confidence'] >= .65)
    axes = dict(all=np.ones(len(visible),bool),direct=visible,grey=grey,
                high=high, outside_A=uncovered_visible,other_visible=visible & ~high & ~uncovered_visible)
    pre = readout(joint,selected)
    results = dict(V4_calibrated_base=score_labels(readout(joint,base),truth,axes),
                   V4_selected_no_surface=score_labels(pre,truth,axes))
    fills,_,_ = apply_gray_completion(ctx,normals,selected,archive)
    pred = readout(joint,selected)
    for n in VOCABS:
        np.testing.assert_array_equal(pred[n][visible],pre[n][visible])
    results['V4_selected'] = score_labels(pred,truth,axes)
    stats = dict(vertices=len(visible),visible=int(visible.sum()),grey=int(grey.sum()),surface=len(fills),
                 mix=len(mix),recover_odise=len(fallback),outside_A=int(uncovered_visible.sum()))
    return results,stats


def summarize(report, groups):
    rows = list(report['by_scene'].values())
    summed = {a:{n:{d:np.sum([r['counts'][a][n][d] for r in rows],axis=0)
                    for d in rows[0]['counts'][a][n]} for n in VOCABS} for a in ARMS}
    return {a:{n:{d:{g:metrics(y,k) for g,k in groups[n].items()} for d,y in v.items()}
               for n,v in p.items()} for a,p in summed.items()}


def boot_iou(r, group):
    gt,pred,tp,_ = r
    have = group & (gt>0)
    return 100*np.mean(tp[have]/(gt+pred-tp)[have]) if have.any() else np.nan


def paired_comparison(report, groups):
    rows = list(report['by_scene'].values())
    rng = np.random.default_rng(46)
    samples = rng.integers(len(rows),size=(2000,len(rows)))
    result = {}
    for rival in ('V3','V4_original'):
        result[rival] = {}
        for n in VOCABS:
            ours, theirs = (np.asarray([r['counts'][arm][n]['all'] for r in rows])
                            for arm in ('V4_selected',rival))
            result[rival][n] = {}
            for name,mask in groups[n].items():
                dist = [boot_iou(ours[s].sum(0),mask)-boot_iou(theirs[s].sum(0),mask) for s in samples]
                diff = np.asarray([boot_iou(o,mask)-boot_iou(t,mask) for o,t in zip(ours,theirs)])
                result[rival][n][name] = dict(delta=float(boot_iou(ours.sum(0),mask)-boot_iou(theirs.sum(0),mask)),
                                             bootstrap_95=np.nanpercentile(dist,[2.5,97.5]).tolist(),
                                             scene_wins=int((diff>0).sum()),scene_scored=int(np.isfinite(diff).sum()))
    return result


@torch.inference_mode()
def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument('--out',type=Path,required=True)
    opts.add_argument('--count',type=int,default=N_SCENES)
    opts.add_argument('--seed',default=SEED)
    opts.add_argument('--aggregate-with',type=Path)
    args = opts.parse_args()
    if args.count<2:
        opts.error('--count must be at least 2')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    root = V4/'teacher-metrics'
    if args.out.is_file():
        report = json.loads(args.out.read_bytes())
        assert report['seed'] == args.seed and len(report['scenes']) == args.count
    else:
        scenes, prior, excluded = locked_cohort(root,args.out,args.seed,args.count)
        report = dict(split='official train, fixed independent rooms', seed=args.seed, scenes=scenes,
                      prior_reports_excluded=prior, prior_rooms_excluded=excluded, by_scene={},
                      gray='same-surface completion takes precedence over existing V4 mesh/nearest fallback')
        save_json(args.out,report)
    groups = {n:{'all':np.ones(int(n),bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz',allow_pickle=False) as z:
        groups['200'].update({g:z[g] for g in ('head','common','tail')})
    prior = None
    if args.aggregate_with is not None:
        prior = json.loads(args.aggregate_with.read_bytes())
        if len(prior['by_scene']) != len(prior['scenes']) or prior['gray'] != report['gray']:
            raise ValueError('The pooled reference must be complete and use the same gray policy')
        rooms = lambda scenes: {SCENE.fullmatch(s)[1] for s in scenes}
        if rooms(prior['scenes']) & rooms(report['scenes']):
            raise ValueError('The two cohorts have overlapping ScanNet rooms')
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    models,encoder = load_frozen_model(),visual_encoder(Path('weights').resolve())
    maps,thermal = label_maps(),ThermalGuard()
    for scene in report['scenes']:
        if scene in report['by_scene']:
            continue
        started = monotonic()
        truth,_ = train_ground_truth(scene,V3/'geometry',maps)
        for device, batch, chunk in (('cuda',4,4096),('cpu',2,2048),('cpu',1,1024)):
            try:
                counts,stats = scene_trial(scene,models,encoder,joint,thermal,truth,device,batch,chunk)
                break
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                print(scene,'reducing batch and running the index on CPU',flush=True)
            models[0].cpu(); encoder.cpu()
            gc.collect();torch.cuda.empty_cache()
        v3 = json.loads((V3/'teacher-metrics/train'/f'{scene}.json').read_bytes())['counts']
        old = json.loads((root/'scenes'/f'{scene}.json').read_bytes())['counts']
        counts['V3'] = {n:{'all':v3[n]} for n in VOCABS}
        counts['V4_original'] = {n:{d:old[k][n] for d,k in (('all','full'),('direct','observed'),('grey','propagated'))}
                                 for n in VOCABS}
        for n in VOCABS:
            for a in ARMS:
                np.testing.assert_array_equal(counts[a][n]['all'][0],counts['V3'][n]['all'][0])
            for a in ('direct','grey'):
                np.testing.assert_array_equal(counts['V4_selected'][n][a][0],counts['V4_original'][n][a][0])
        report['by_scene'][scene] = dict(stats=stats,counts=counts,seconds=monotonic()-started,
                                        peak_gpu_bytes=torch.cuda.max_memory_allocated())
        report['metrics'] = summarize(report,groups)
        save_json(args.out,report)
        print(len(report['by_scene']),scene,stats, {a:[round(report['metrics'][a][n]['all']['all']['mIoU'],3)
              for n in VOCABS] for a in ARMS},flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    assert len(report['by_scene']) == len(report['scenes'])
    report['paired'] = paired_comparison(report,groups)
    if prior is not None:
        pooled = {'by_scene':{**prior['by_scene'],**report['by_scene']}}
        report['pooled'] = dict(reference=str(args.aggregate_with), scenes=list(pooled['by_scene']),
                                metrics=summarize(pooled,groups), paired=paired_comparison(pooled,groups))
    save_json(args.out,report)


if __name__=='__main__':
    main()
