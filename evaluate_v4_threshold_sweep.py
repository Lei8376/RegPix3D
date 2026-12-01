"""Tune V4 consensus seeds and mask retrieval on train, then score fixed settings on val."""

from project_paths import V3_ROOT

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_v4_core_probe import (
    MIN_OVERLAP, associate, camera_votes, load_frames, load_instance_gt, load_pixel_banks,
    lseg_scores, normalized, select_anchors,
)
from sonata_full_data import ROOT, save_json


CORE_GRID = (.45,.50,.60,.65,.70,.75,.80,.85)
COVER_GRID = (.25,.35,.50,.65,.80)
WIDE_CORE_GRID = (.25,.35,.45,.50,.60,.70,.80)
WIDE_COVER_GRID = (.10,.15,.20,.25,.35,.50,.65,.80)
PART_GRID = (.65,.80)
SEMANTIC_GRID = (('off',None),('margin',.00),('margin',.05),('margin',.10),
                 ('cosine',.65),('cosine',.75),('cosine',.85))


@dataclass(frozen=True)
class Recipe:
    source: str
    cover: float | None
    part: float | None
    semantic: str
    cut: float | None
    anchor_cover: float | None = None


def load_scene(stage, scene, plan):
    evidence = stage/scene
    manifest = json.loads((evidence/'capture.json').read_text())
    split = manifest['split']
    with np.load(evidence/'mesh.npz',allow_pickle=False) as data:
        xyz = data['xyz']
    reference = V3_ROOT/'geometry/train' if split=='train' else V3_ROOT/'validation'
    with np.load(reference/f'{scene}.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(xyz,data['coord'])
    frames = load_frames(evidence,manifest)
    anchors = select_anchors(frames,plan['anchor_seed'],plan['anchors'])
    seen = np.zeros(len(xyz),bool)
    for frame in frames:
        seen[frame.ids] = True
    return evidence,manifest,xyz,frames,anchors,seen


def native_truth(manifest,xyz):
    scene = manifest['scene']
    folder = ROOT/'assets'/('train-eval' if manifest['split']=='train' else 'val')/scene
    try:
        return load_instance_gt(folder,scene,len(xyz))
    except (FileNotFoundError, ValueError):
        if manifest['split'] != 'val' or not (folder/'v2').is_dir():
            raise
        return load_instance_gt(folder/'v2',scene,len(xyz))


def score_target(frame, query, labels, names, seen):
    ids = frame.ids[frame.masks[query]]
    match = labels[ids]
    counts = np.bincount(match[match>=0])
    if not len(counts) or counts.max()<.65*counts.sum():
        return None
    owner = int(counts.argmax())
    return labels==owner, labels>=0, int(((labels==owner)&seen).sum()), names[owner]


def keys(frames):
    return [(i,q) for i, frame in enumerate(frames) for q in range(len(frame.masks))]


def projected_masks(frames, entries):
    return [np.sort(frames[i].ids[frames[i].masks[q]]) for i,q in entries]


def direct_overlaps(frames, anchor, entries, vertices):
    i,q = anchor
    frame = frames[i]
    seed = np.zeros(vertices,bool)
    seed[frame.ids[frame.masks[q]]] = True
    hits = []
    fractions = []
    for view in frames:
        known = frame.lookup[view.ids]>=0
        present = seed[view.ids]
        intersection = view.masks[:,present].sum(axis=1)
        size = view.masks[:,known].sum(axis=1)
        hits.extend(intersection)
        fractions.extend(np.minimum(intersection/np.maximum(size,1),intersection/max(1,present.sum())))
    return seed,np.asarray(hits),np.asarray(fractions)


def seed_core(entries, point_masks, frames, anchor, seed, hits, fractions, cutoff):
    source = frames[anchor[0]].camera
    selected = np.flatnonzero((hits>=MIN_OVERLAP)&(fractions>=cutoff))
    strong = [int(x) for x in selected if frames[entries[x][0]].camera!=source]
    core = np.zeros(len(seed),bool)
    for x in strong:
        common = point_masks[x][seed[point_masks[x]]]
        core[common] = True
    return core,strong


def mask_score(indices, gt):
    match, labeled, total, _ = gt
    tp = int(match[indices].sum())
    fp = int((labeled[indices]&~match[indices]).sum())
    return dict(tp=tp,fp=fp,fn=total-tp,iou=tp/max(total+fp,1),recall=tp/max(total,1),
                precision=tp/max(tp+fp,1),size=len(indices))


def summarize_mask(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    average = lambda name:float(np.mean([r[name] for r in results]))
    return dict(anchors=len(results),nonempty=sum(r['size']>0 for r in results),
                precision=tp/max(tp+fp,1),mean_iou=average('iou'),mean_recall=average('recall'),
                tp=tp,fp=fp,fn=sum(r['fn'] for r in results))


def measure_cores(cohort,stage,plan,cuts):
    rows = defaultdict(list)
    scene_counts = {}
    for scene in cohort:
        _,meta,xyz,frames,anchors,seen = load_scene(stage,scene,plan)
        entries = keys(frames)
        point_masks = projected_masks(frames,entries)
        labels,names = native_truth(meta,xyz)
        scene_counts[scene] = dict(frames=len(frames),anchors=len(anchors))
        for anchor in anchors:
            seed,hits,fractions = direct_overlaps(frames,anchor,entries,len(xyz))
            gt = score_target(frames[anchor[0]],anchor[1],labels,names,seen)
            if gt is None:
                continue
            for cut in cuts:
                core,_ = seed_core(entries,point_masks,frames,anchor,seed,hits,fractions,cut)
                rows[cut].append(dict(scene=scene,frame=frames[anchor[0]].name,query=anchor[1],
                                      category=gt[-1],**mask_score(np.flatnonzero(core),gt)))
    return {str(k):dict(**summarize_mask(v),per_anchor=v) for k,v in rows.items()},scene_counts


def lock_core(rows):
    # Target at least 90% pooled core purity and retain a seed for half the anchors.
    prefer = [k for k,v in rows.items() if v['precision']>=.90 and v['nonempty']*2>=v['anchors']]
    if prefer:
        return float(max(prefer,key=lambda k:rows[k]['mean_recall']))
    return float(max(rows,key=lambda k:rows[k]['mean_iou']))


def feature_references(frames,entries,anchor,strong):
    i,q = anchor
    by_cam = defaultdict(list)
    by_cam[frames[i].camera].append(frames[i].embeddings[q])
    for x in strong:
        j,k = entries[x]
        by_cam[frames[j].camera].append(frames[j].embeddings[k])
    return {c:normalized(np.mean(e,axis=0)) for c,e in by_cam.items()}


def mask_measurements(frames,reference,feature_refs):
    hits,covers,parts,cosines,margins = [],[],[],[],[]
    for view in frames:
        local = reference[view.ids]
        inter = view.masks[:,local].sum(axis=1)
        size = view.masks.sum(axis=1)
        coverage = inter/max(1,local.sum())
        part = inter/np.maximum(size,1)
        others = [v for c,v in feature_refs.items() if c!=view.camera]
        cosine = (view.embeddings@normalized(np.mean(others,axis=0)) if others
                  else np.full(len(size),np.nan))
        rivals = (coverage<.15)&(part<.15)&(size>=MIN_OVERLAP)
        margin = cosine - np.quantile(cosine[rivals],.8) if rivals.any() else np.full(len(size),np.nan)
        for collector,values in zip((hits,covers,parts,cosines,margins),(inter,coverage,part,cosine,margin)):
            collector.extend(values)
    return tuple(np.asarray(x) for x in (hits,covers,parts,cosines,margins))


def retrieve(arm,measurement,preserved):
    hits,cover,part,cosine,margin = measurement
    geometry = cover >= arm.cover if arm.cover is not None else np.zeros(len(cover),bool)
    if arm.part is not None:
        geometry |= part >= arm.part
    chosen = (hits>=MIN_OVERLAP)&geometry
    if arm.semantic!='off':
        score = cosine if arm.semantic=='cosine' else margin
        # Geometry stays available when an independent semantic comparison is missing.
        chosen &= ~np.isfinite(score)|(score>=arm.cut)
    return np.union1d(np.flatnonzero(chosen),preserved)


def unions_by_camera(point_masks,camera_index,selected,vertices,core):
    count = np.zeros(vertices,np.uint8)
    groups = camera_index[selected]
    for c in np.unique(groups):
        ids = selected[groups==c]
        cover = np.unique(np.concatenate([point_masks[x] for x in ids]))
        count[cover] += 1
    union = np.flatnonzero((count>0)|core)
    final = np.flatnonzero((count>=2)|core)
    return union, final


def grid(covers):
    candidates = [Recipe('anchor',cover,part,'off',None) for cover,part in product(covers,(None,*PART_GRID))]
    candidates += [Recipe('core',cover,part,method,cut)
                   for cover,part,(method,cut) in product(covers,(None,*PART_GRID),SEMANTIC_GRID)]
    return candidates


def labeled_masks(selected,entries):
    matches = defaultdict(list)
    for x in selected:
        i,j = entries[x]
        matches[i].append((j,0,0.,0.,'sweep'))
    return matches


def measure_retrieval(cohort,stage,plan,cells,*,lseg_arms=(),keep_seed_masks=True):
    rows = defaultdict(list)
    for scene in cohort:
        start = time.monotonic()
        evidence,meta,xyz,frames,anchors,seen = load_scene(stage,scene,plan)
        entries = keys(frames)
        entry_ids = {key:i for i,key in enumerate(entries)}
        camera_index = np.asarray([frames[i].camera for i,_ in entries])
        point_masks = projected_masks(frames,entries)
        labels,names = native_truth(meta,xyz)
        banks = load_pixel_banks(frames,len(xyz),evidence) if lseg_arms else None
        for anchor in anchors:
            seed,hits,fractions = direct_overlaps(frames,anchor,entries,len(xyz))
            gt = score_target(frames[anchor[0]],anchor[1],labels,names,seen)
            if gt is None:
                continue
            original = associate(frames,len(xyz),anchor)
            legacy = np.asarray([entry_ids[i,q[0]] for i,m in original.items() for q in m],np.int32)
            for cutoff,recipes in cells.items():
                core,strong = seed_core(entries,point_masks,frames,anchor,seed,hits,fractions,cutoff)
                refs = feature_references(frames,entries,anchor,strong)
                references = {'anchor':seed,'core':core if core.any() else seed}
                sources = {a.source for _,a in recipes}.difference({'legacy','hybrid'})
                if any(a.source=='hybrid' for _,a in recipes):
                    sources.update(('anchor','core'))
                measurements = {n:mask_measurements(frames,references[n],refs) for n in sources}
                preserved = np.asarray([entry_ids[anchor],*(strong if keep_seed_masks else [])],np.int32)
                @lru_cache(maxsize=128)
                def projected(selected):
                    return unions_by_camera(point_masks,camera_index,np.asarray(selected,dtype=np.int32),len(xyz),core)
                old_union,old_final = projected(tuple(np.union1d(legacy,preserved)))
                for name,recipe in recipes:
                    if recipe.source=='legacy':
                        chosen = np.union1d(legacy,preserved)
                    elif recipe.source=='hybrid':
                        a = retrieve(replace(recipe,cover=recipe.anchor_cover),measurements['anchor'],preserved)
                        u = retrieve(recipe,measurements['core'],preserved)
                        chosen = np.union1d(a,u)
                    else:
                        chosen = retrieve(recipe,measurements[recipe.source],preserved)
                    union,final = projected(tuple(chosen))
                    extra = np.setdiff1d(union,old_union,assume_unique=True)
                    record = dict(scene=scene,frame=frames[anchor[0]].name,query=anchor[1],category=gt[-1],
                                  fallback=not core.any(),unions=mask_score(union,gt),final=mask_score(final,gt),
                                  prior_same_core=mask_score(old_final,gt),
                                  new_true=int(gt[0][extra].sum()),new_false=int((gt[1][extra]&~gt[0][extra]).sum()),
                                  candidates=len(chosen),core_points=int(core.sum()))
                    if name in lseg_arms:
                        found = labeled_masks(chosen,entries)
                        _,_,_,exterior,_,_,_,_ = camera_votes(frames,found,len(xyz),allow_weak_exterior=False)
                        disputed = union[~core[union]]
                        _,n,accept,reject,_ = lseg_scores(xyz,disputed,core,exterior,banks)
                        keep = np.isin(disputed,final,assume_unique=True)
                        after = (keep|accept)&~reject
                        with_lseg = np.union1d(np.flatnonzero(core),disputed[after])
                        record.update(lseg=mask_score(with_lseg,gt),lseg_scoreable=int((n>=2).sum()),
                                      lseg_new_true=int(gt[0][disputed[after&~keep]].sum()),
                                      lseg_new_false=int((gt[1][disputed[after&~keep]]&~gt[0][disputed[after&~keep]]).sum()),
                                      lseg_drop_true=int(gt[0][disputed[keep&~after]].sum()),
                                      lseg_drop_false=int((gt[1][disputed[keep&~after]]&~gt[0][disputed[keep&~after]]).sum()))
                    rows[name].append(record)
                projected.cache_clear()
        print(f'{scene} retrieval {len(frames)} frames, {time.monotonic()-start:.1f}s',flush=True)
    return rows


def summarize_retrieval(rows):
    result = {}
    for name,r in rows.items():
        value = dict(union=summarize_mask([x['unions'] for x in r]),
                     final=summarize_mask([x['final'] for x in r]),
                     prior_same_core=summarize_mask([x['prior_same_core'] for x in r]),
                     **{k:sum(x[k] for x in r) for k in ('fallback','new_true','new_false','candidates','core_points')})
        if 'lseg' in r[0]:
            value.update(lseg=summarize_mask([x['lseg'] for x in r]),
                         **{k:sum(x[k] for x in r) for k in
                            ('lseg_scoreable','lseg_new_true','lseg_new_false','lseg_drop_true','lseg_drop_false')})
        result[name] = value
    return result


def choose_recipe(names,results,recipes=None):
    winner = max(names,key=lambda n:results[n]['final']['mean_iou'])
    near = [n for n in names if results[winner]['final']['mean_iou']-results[n]['final']['mean_iou']<=.003]
    if recipes is not None:
        precision = max(results[n]['final']['precision'] for n in near)
        near = [n for n in near if precision-results[n]['final']['precision']<=.002]
        return max(near,key=lambda n:(recipes[n].semantic=='off',recipes[n].part is None,
                                      results[n]['final']['mean_iou']))
    return max(near,key=lambda n:(results[n]['final']['precision'],results[n]['final']['mean_iou']))


def inspect_sources(run,stage,plan):
    prior = json.loads((run/'wide/dev-sweep.json').read_text())
    anchor = Recipe(**prior['locked']['anchor_best'])
    core = Recipe(**prior['locked']['best'])
    hybrid = replace(core,source='hybrid',anchor_cover=anchor.cover)
    controls = [('anchor',anchor),('core',core),('hybrid',hybrid),
                ('anchor_with_native',replace(anchor,semantic='cosine',cut=.65))]
    selected = prior['selected_core']
    cells = {selected:controls}
    for cut in (.50,.80):
        cells[cut] = [(f'{n}_seed_{int(100*cut)}',r) for n,r in controls[:3]]
    dev = measure_retrieval(plan['dev'],stage,plan,cells,keep_seed_masks=False)
    save_json(run/'source-recipes.json',dict(recipes={n:{'core':c,**asdict(a)}
        for c,cc in cells.items() for n,a in cc},development=summarize_retrieval(dev)))
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        val = measure_retrieval(plan['val'],stage,plan,cells,keep_seed_masks=False,
                                lseg_arms=('anchor','core','hybrid','anchor_seed_50'))
    save_json(run/'source-results.json',dict(validation=summarize_retrieval(val),per_anchor=val,
              peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--wide',action='store_true',
                        help='Search seed and retrieval thresholds jointly, screening complete seed-mask tails too')
    parser.add_argument('--source-check',action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    plan = json.loads((args.run/'plan.json').read_text())
    stage = Path(plan['evidence'])
    if args.source_check:
        inspect_sources(args.run,stage,plan)
        return
    out = args.run/'wide' if args.wide else args.run
    out.mkdir(exist_ok=True)
    cuts,covers = (WIDE_CORE_GRID,WIDE_COVER_GRID) if args.wide else (CORE_GRID,COVER_GRID)
    dev_cores,dev_scenes = measure_cores(plan['dev'],stage,plan,cuts)
    selected_core = lock_core(dev_cores)
    recipes = {f'grid-{i:03d}':r for i,r in enumerate(grid(covers))}
    recipes['original'] = Recipe('legacy',.72,None,'margin',.05)
    if args.wide:
        cells = {cut:[(f'{cut}:{n}',r) for n,r in recipes.items()] for cut in cuts}
        dev_raw = measure_retrieval(plan['dev'],stage,plan,cells,keep_seed_masks=False)
        joint = summarize_retrieval(dev_raw)
        del dev_raw
        eligible = [k for k,v in dev_cores.items() if v['precision']>=.90 and v['nonempty']*2>=v['anchors']]
        eligible = eligible or list(dev_cores)
        by_seed = {c:{n:joint[f'{float(c)}:{n}'] for n in recipes} for c in eligible}
        best_seed = {c:choose_recipe([n for n,r in recipes.items() if r.source=='core'],data,recipes)
                     for c,data in by_seed.items()}
        selected = max(best_seed,key=lambda c:by_seed[c][best_seed[c]]['final']['mean_iou'])
        selected_core = float(selected)
        dev_results = by_seed[selected]
        save_json(out/'joint-train-grid.json',joint)
    else:
        dev_raw = measure_retrieval(plan['dev'],stage,plan,{selected_core:list(recipes.items())})
        dev_results = summarize_retrieval(dev_raw)
    groups = {
        'anchor_best': [n for n,r in recipes.items() if r.source=='anchor'],
        'core_cover_best': [n for n,r in recipes.items() if r.source=='core' and r.part is None and r.semantic=='off'],
        'core_geometry_best': [n for n,r in recipes.items() if r.source=='core' and r.semantic=='off'],
        'core_semantic_best': [n for n,r in recipes.items() if r.source=='core' and r.semantic!='off'],
        'best': [n for n,r in recipes.items() if r.source=='core'],
    }
    chosen = {group:choose_recipe(names,dev_results,recipes if args.wide else None)
              for group,names in groups.items()}
    locked = {k:asdict(recipes[n]) for k,n in chosen.items()}
    save_json(out/'dev-sweep.json',dict(cores=dev_cores,selected_core=selected_core,scenes=dev_scenes,
              recipes={k:asdict(v) for k,v in recipes.items()},retrieval=dev_results,chosen=chosen,locked=locked))
    print(f'Locked core={selected_core} retrieval={locked}',flush=True)

    val_cores,val_scenes = measure_cores(plan['val'],stage,plan,cuts)
    winner = recipes[chosen['best']]
    base_recipe = [('original',recipes['original']), *((name,recipes[k]) for name,k in chosen.items()),
                   ('same_threshold_from_anchor',replace(winner,source='anchor')),
                   ('same_threshold_without_semantics',replace(winner,semantic='off',cut=None)),
                   ('same_threshold_without_part',replace(winner,part=None)),
                   ('retrieve_50',replace(winner,cover=.50))]
    configs = defaultdict(list,{selected_core:base_recipe})
    configs[.50].append(('core_50',winner))
    configs[.80].append(('core_80',winner))
    if args.wide:
        for cut in cuts:
            if cut in (.50,.80,selected_core):
                continue
            configs[cut].append((f'core_{int(100*cut)}',winner))
        configs[selected_core] += [(f'retrieve_{int(100*c)}',replace(winner,cover=c))
                                   for c in covers if c not in (.50,winner.cover)]
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        val_raw = measure_retrieval(plan['val'],stage,plan,configs,lseg_arms=('best','original'),
                                    keep_seed_masks=not args.wide)
    val_results = summarize_retrieval(val_raw)
    save_json(out/'val-results.json',dict(cores=val_cores,selected_core=selected_core,scenes=val_scenes,
              recipes={n:{'core':c,**asdict(a)} for c,cc in configs.items() for n,a in cc},
              retrieval=val_results,per_anchor=val_raw,seconds=time.monotonic()-start,
              peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))
    print('Finished holdout evaluation',flush=True)


if __name__=='__main__':
    main()
