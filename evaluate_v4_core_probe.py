"""Probe whether LSeg can expand an independently projected ODISE consensus core."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from sonata_full_data import ROOT, save_json


MIN_OVERLAP = 20
CORE_FRACTION = 2 / 3
GEOMETRY_THRESHOLD = .60
PIXEL_MARGIN = .05
NEIGHBORS = 12
NEIGHBOR_RADIUS = .30
SCORES = ('coverage', 'odise', 'lseg')


@dataclass
class Frame:
    name: str
    camera: int
    ids: np.ndarray
    masks: np.ndarray
    embeddings: np.ndarray
    lookup: np.ndarray
    query: np.ndarray


def load_frames(evidence, manifest):
    frames = []
    for record in manifest['frames']:
        name = record['id']
        with np.load(evidence/f'mask-{name}.npz',allow_pickle=False) as saved:
            ids, masks, embedding = (saved[k] for k in ('ids','masks','embedding'))
        lookup = np.full(manifest['vertices'], -1, np.int32)
        lookup[ids] = np.arange(len(ids),dtype=np.int32)
        query = np.full(len(ids),-1,np.int32)
        if len(masks):
            claimed = masks.any(axis=0)
            query[claimed] = masks[:,claimed].argmax(axis=0)
        frames.append(Frame(name,record['camera'],ids,masks,embedding,lookup,query))
    return frames


def select_anchors(frames, seed, count):
    eligible = [(i,j) for i,view in enumerate(frames) for j,n in enumerate(view.masks.sum(axis=1)) if n>=100]
    rng = np.random.default_rng(seed)
    result = []
    frames_used = set()
    for index in rng.permutation(len(eligible)):
        frame, query = eligible[index]
        if frame in frames_used:
            continue
        result.append((frame,query))
        frames_used.add(frame)
        if len(result)==count:
            break
    return result


def associate(frames, vertices, anchor):
    source, query = anchor
    reference = frames[source]
    target = np.zeros(vertices,bool)
    target[reference.ids[reference.masks[query]]] = True
    embedding = reference.embeddings[query]
    rows = {}
    for i,view in enumerate(frames):
        if i == source:
            rows[i] = [(query, int(target.sum()), 1., 1., 'anchor')]
            continue
        jointly_visible = reference.lookup[view.ids]>=0
        mask_coverage = target[view.ids]
        region = view.masks[:,jointly_visible]
        support = region[:,mask_coverage[jointly_visible]].sum(axis=1)
        inside = support / np.maximum(region.sum(axis=1),1)
        recall = support / max(1,int(mask_coverage.sum()))
        semantic = view.embeddings @ embedding
        rivals = semantic[(region.sum(axis=1) >= MIN_OVERLAP) & (inside < .20)]
        if len(rivals):
            margin = semantic - np.quantile(rivals, .8)
        else:
            margin = np.zeros_like(semantic)
        shape = (support >= MIN_OVERLAP) & (inside >= .72)
        rescue = (support >= MIN_OVERLAP) & (inside >= .55) & (margin >= .05)
        indices = np.flatnonzero(shape | rescue)
        if len(indices):
            rows[i] = [(int(j), int(support[j]), float(inside[j]), float(recall[j]),
                        'geometry' if shape[j] else 'odise') for j in indices]
    return rows


def camera_votes(frames, matches, num_vertices, allow_weak_exterior):
    cameras = sorted({frames[i].camera for i in matches})
    positive = np.zeros((len(cameras),num_vertices),np.int16)
    visible = np.zeros_like(positive)
    rival = np.zeros_like(positive)
    strict = np.ones(num_vertices,bool)
    prototypes = defaultdict(list)
    for i,matched in matches.items():
        frame = frames[i]
        c = cameras.index(frame.camera)
        queries = [m[0] for m in matched]
        covered = frame.masks[queries].any(axis=0)
        visible[c,frame.ids] += 1
        positive[c,frame.ids[covered]] += 1
        rival[c,frame.ids[(frame.query>=0)&~covered]] += 1
        intersection = np.zeros(num_vertices,bool)
        intersection[frame.ids[covered]] = True
        strict &= intersection
        prototypes[frame.camera].append(frame.embeddings[queries].mean(axis=0))
    seen = visible > 0
    support = positive > 0
    coverage = (positive / np.maximum(visible,1)).sum(axis=0) / np.maximum(seen.sum(axis=0),1)
    majority = ((positive*2 >= visible) & seen).sum(axis=0)
    certain_negative = ((rival*2 > visible) & (positive==0)).sum(axis=0)
    union = support.any(axis=0)
    core = union & (majority >= 2) & (coverage >= CORE_FRACTION) & (certain_negative==0)
    exterior = ~union & (certain_negative >= 2)
    if allow_weak_exterior and not exterior.any():
        exterior = ~union & (certain_negative >= 1)
    return union, core, strict, exterior, coverage, support.sum(axis=0), seen.sum(axis=0), prototypes


def normalized(vector):
    return vector / max(float(np.linalg.norm(vector)),1e-8)


def odise_scores(frames, matches, prototypes, points, vertices):
    lookup = np.full(vertices,-1,dtype=np.int32)
    lookup[points] = np.arange(len(points))
    camera_ref = {cam:normalized(np.mean(values,axis=0)) for cam,values in prototypes.items()}
    sums = defaultdict(lambda:np.zeros(len(points),np.float64))
    seen = defaultdict(lambda:np.zeros(len(points),np.int32))
    for i in matches:
        frame = frames[i]
        others = [ref for cam,ref in camera_ref.items() if cam!=frame.camera]
        if not others:
            continue
        ref = normalized(np.mean(others, axis=0))
        index = lookup[frame.ids]
        use = (index>=0)&(frame.query>=0)
        rows = index[use]
        values = frame.embeddings @ ref
        sums[frame.camera][rows] += values[frame.query[use]]
        seen[frame.camera][rows] += 1
    output = np.zeros(len(points),np.float64)
    count = np.zeros(len(points),np.int32)
    for cam,n in seen.items():
        output += sums[cam]/np.maximum(n,1)
        count += n>0
    return np.divide(output,count,out=np.full(len(points),np.nan),where=count>0), count


def pixel_arrays(frames, evidence, reader):
    def load(frame):
        return np.load(evidence/f'pixel-{frame.name}.npy',allow_pickle=False)

    if reader is None:
        for frame in frames:
            yield frame, load(frame)
        return
    frames=iter(frames)
    frame=next(frames,None)
    if frame is None:
        return
    pending=reader.submit(load,frame)
    for next_frame in frames:
        values=pending.result()
        pending=reader.submit(load,next_frame)
        yield frame,values
        frame=next_frame
    yield frame,pending.result()


def load_pixel_banks(frames, vertices, evidence, *, bank_device='cuda', prefetch_io=False,
                     bank_file=None, pooled_only=False):
    cameras = sorted({frame.camera for frame in frames})
    shape = (len(cameras), vertices, 512)
    if pooled_only:
        bank = None
    elif bank_file is not None and bank_device == 'cpu' and np.prod(shape) * 2 > 4 * 2**30:
        bank = torch.from_numpy(np.memmap(bank_file, mode='w+', dtype=np.float16, shape=shape))
    else:
        bank = torch.empty(shape, device=bank_device, dtype=torch.float16)
    have = np.zeros((len(cameras),vertices),bool)
    pooled = torch.zeros((vertices,512),device='cuda')
    with (ThreadPoolExecutor(max_workers=1) if prefetch_io else nullcontext()) as reader:
        for i,cam in enumerate(cameras):
            sums = torch.zeros_like(pooled)
            camera_frames=(frame for frame in frames if frame.camera == cam)
            for f,values in pixel_arrays(camera_frames,evidence,reader):
                feat = torch.as_tensor(values,device='cuda',dtype=torch.float32)
                sums.index_add_(0,torch.as_tensor(f.ids,device='cuda',dtype=torch.long),F.normalize(feat,dim=1))
                have[i,f.ids] = True
            group = F.normalize(sums,dim=1).half()
            if bank is not None:
                bank[i].copy_(group)
            pooled += group
    return cameras, bank, pooled, have


def lseg_scores(xyz, points, core, exterior, banks, *, candidate_features=None):
    cameras, bank, total, have = banks
    geometric = np.zeros((len(cameras),len(points)),np.float32)
    available = np.zeros_like(geometric,dtype=bool)
    references = []
    for group in range(len(cameras)):
        other = (have.sum(axis=0) - have[group])>0
        inner = np.flatnonzero(core&other)
        outside = np.flatnonzero(exterior&other)
        test = np.flatnonzero(have[group,points])
        if min(len(inner),len(outside))<NEIGHBORS or not len(test):
            continue
        da, ia = cKDTree(xyz[inner]).query(xyz[points[test]],k=NEIGHBORS,distance_upper_bound=NEIGHBOR_RADIUS)
        db, ib = cKDTree(xyz[outside]).query(xyz[points[test]],k=NEIGHBORS,distance_upper_bound=NEIGHBOR_RADIUS)
        nearby = np.isfinite(da[:,-1]) & np.isfinite(db[:,-1])
        test, ia, ib = test[nearby], inner[ia[nearby]], outside[ib[nearby]]
        references.append((test, ia, ib))
        for start in range(0,len(test),2048):
            sl = slice(start,start+2048)
            a,b = (torch.as_tensor(p[sl],device='cuda',dtype=torch.long) for p in (ia,ib))
            if bank.is_cuda:
                inner_bank, outer_bank = bank[group,a], bank[group,b]
            else:
                inner_bank = bank[group,ia[sl]].to(total.device)
                outer_bank = bank[group,ib[sl]].to(total.device)
            ref_a = F.normalize(F.normalize(total[a]-inner_bank,dim=2).mean(dim=1),dim=1)
            ref_b = F.normalize(F.normalize(total[b]-outer_bank,dim=2).mean(dim=1),dim=1)
            point_ids = points[test[sl]]
            f = bank[group,point_ids].to(total.device).float()
            if candidate_features is not None:
                f = candidate_features(cameras[group], point_ids, f)
            geometric[group,test[sl]] = ((ref_a-ref_b)*f).sum(dim=1).cpu().numpy()
            available[group,test[sl]] = True
    count = available.sum(axis=0)
    score = np.divide(geometric.sum(axis=0),count,out=np.full(len(points),np.nan),where=count>0)
    positive = ((geometric>=PIXEL_MARGIN)&available).sum(axis=0)
    negative = ((geometric<=-PIXEL_MARGIN)&available).sum(axis=0)
    # Two independent camera groups and no strong opposite semantic observation.
    return score, count, (positive>=2)&(negative==0), (negative>=2)&(positive==0), references


def predict(xyz, frames, anchor, banks, verified, strong_pairs):
    matches = associate(frames, len(xyz), anchor)
    union, core, strict, outside, coverage, support, visible, refs = camera_votes(
        frames,matches,len(xyz),allow_weak_exterior=not verified,
    )
    strong = {
        i: [row for row in observations if min(row[2], row[3]) >= .80]
        for i, observations in matches.items()
    }
    strong = {i: rows for i, rows in strong.items() if rows}
    view, query = frames[anchor[0]], anchor[1]
    seed = np.zeros(len(xyz),bool)
    seed[view.ids[view.masks[query]]] = True
    independent = sum(frames[i].camera != view.camera for i in strong)
    if strong_pairs:
        # Contrast only the core and reference selection. The union and coverage
        # scores still use the same candidate pool as the earlier experiment.
        _, core, _, _, _, _, _, _ = camera_votes(frames,strong,len(xyz),allow_weak_exterior=False)
        core &= seed
    points = np.flatnonzero(union&~core)
    odise, odise_count = odise_scores(frames,matches,refs,points,len(xyz))
    inner = core
    if verified:
        inner = core & seed
        outside &= (view.lookup>=0) & ~seed
    pixel, pixel_count, accept, reject, references = lseg_scores(xyz,points,inner,outside,banks)
    take = coverage[points] >= GEOMETRY_THRESHOLD
    outputs = {'core':np.zeros(len(points),bool),'union':np.ones(len(points),bool),
               'coverage':take,'coverage_lseg_veto':take & ~reject,
               'coverage_lseg_expand':(take | accept) & ~reject}
    if strong_pairs:
        outputs['core_lseg_only'] = accept
    return dict(matches=matches,union=union,core=core,strict=strict,points=points,coverage=coverage[points],
                odise=odise,lseg=pixel,odise_count=odise_count,pixel_count=pixel_count,
                accept=accept,reject=reject,outputs=outputs,support=support[points],visible=visible[points],
                references=references,strong_independent_views=independent,
                strong_matches=sum(len(x) for i,x in strong.items() if i!=anchor[0]))


def load_instance_gt(folder, scene, count):
    seg = json.loads((folder/f'{scene}_vh_clean_2.0.010000.segs.json').read_text())
    items = json.loads((folder/f'{scene}.aggregation.json').read_text())['segGroups']
    ids = np.asarray(seg['segIndices'],dtype=np.int32)
    if len(ids)!=count or seg['sceneId']!=scene:
        raise ValueError('GT vertex ordering is incompatible with projection')
    lut = np.full(int(ids.max())+1,-1,np.int32)
    names = {}
    for obj in items:
        lut[obj['segments']] = obj['objectId']
        names[obj['objectId']] = obj['label']
    return lut[ids], names


def roc(y, scores):
    if not y.any() or y.all():
        return None
    yes, no = int(y.sum()), int((~y).sum())
    ranks = rankdata(scores,method='average')
    return float((ranks[y].sum() - yes*(yes+1)/2) / (yes*no))


def compare_scores(data, target, valid):
    common = valid.copy()
    for s in SCORES:
        common &= np.isfinite(data[s])
    truth = target[common]
    out = dict(points=int(common.sum()),positive=int(truth.sum()),negative=int((~truth).sum()),scores={})
    if not common.any():
        return out
    budget = int(data['outputs']['coverage'][common].sum())
    oracle = int(truth.sum())
    for s in SCORES:
        values = data[s][common]
        take = np.argsort(-values,kind='stable')[:budget]
        true = int(truth[take].sum())
        out['scores'][s] = dict(auc=roc(truth,values),retained=budget,retained_true=true,
                               retained_false=budget-true,missed=oracle-true,
                               positive_mean=float(values[truth].mean()) if truth.any() else None,
                               negative_mean=float(values[~truth].mean()) if not truth.all() else None)
    return out


def reference_audit(result, truth, instance):
    """Evaluate the chosen feature references without feeding GT back to the model."""
    refs = Counter()
    clean = np.ones(len(result['points']),bool)
    audited = np.zeros_like(clean)
    for test, left, right in result['references']:
        inner, outer = truth[left], truth[right]
        inner_known, outer_known = inner>=0, outer>=0
        inner_yes, outer_yes = (inner==instance)&inner_known, (outer==instance)&outer_known
        refs.update(dict(inner_seen=int(inner_known.sum()),inner_target=int(inner_yes.sum()),
                         outer_seen=int(outer_known.sum()),outer_target=int(outer_yes.sum())))
        clean[test] &= (inner_yes.sum(axis=1)>=.85*NEIGHBORS) & ((outer_known&~outer_yes).sum(axis=1)>=.85*NEIGHBORS)
        audited[test] = True
    selected = clean & audited & (truth[result['points']]>=0)
    return dict(**refs, clean_points=int(selected.sum()),
                clean_lseg_auc=roc(truth[result['points']][selected]==instance,result['lseg'][selected]))


def stats(result, frames, anchor, truth, names, scene_known):
    view, query = (frames[anchor[0]],anchor[1])
    core = result['core']
    ids = result['points']
    labeled = truth >= 0
    anchor_truth = truth[view.ids[view.masks[query]]]
    counts = np.bincount(anchor_truth[anchor_truth>=0])
    chosen = int(counts.argmax()) if len(counts) else -1
    purity = float(counts.max()/counts.sum()) if len(counts) else 0.
    valid = labeled[ids]
    target = truth == chosen
    expected = target[ids] & valid
    base = result['outputs']['coverage']
    gain = result['outputs']['coverage_lseg_expand'] & ~base
    lost = base & ~result['outputs']['coverage_lseg_expand']
    masks = {}
    for m,take in result['outputs'].items():
        selected = core.copy()
        selected[ids[take]] = True
        good = int((selected & target & labeled).sum())
        extra = int((selected & ~target & labeled).sum())
        gt_count = int((target&scene_known&labeled).sum())
        masks[m] = dict(points=int(selected.sum()),tp=good,fp=extra,fn=gt_count-good,
                        iou=good/max(1,gt_count+extra))
    voted_targets = []
    association_audit = defaultdict(Counter)
    for i,choices in result['matches'].items():
        frame = frames[i]
        voted_targets.append(dict(frame=frame.name,camera=frame.camera,queries=choices))
        for j, _, _, _, source in choices:
            labels = truth[frame.ids[frame.masks[j]]]
            labels = labels[labels>=0]
            if len(labels)>=MIN_OVERLAP:
                share = (labels==chosen).mean()
                key = 'target_dominant' if share>=.65 else 'target_minor' if share<=.35 else 'mixed'
                association_audit[source][key] += 1
    return dict(frame=view.name,query=int(query),instance=chosen,label=names.get(chosen),
                anchor_purity=purity,evaluable=chosen>=0 and purity>=.65,
                anchor_points=int(view.masks[query].sum()),matched_views=len(result['matches']),
                strong_independent_views=result['strong_independent_views'],
                strong_matches=result['strong_matches'],
                matched_camera_groups=len({frames[i].camera for i in result['matches']}),
                multi_mask_views=sum(len(m)>1 for m in result['matches'].values()),
                semantic_rescues=sum(q[4]=='odise' for m in result['matches'].values() for q in m),
                candidate_union=int(result['union'].sum()),strict_intersection=int(result['strict'].sum()),
                core=int(core.sum()),disputed=len(ids),disputed_labelled=int(valid.sum()),
                disputed_true=int(expected.sum()),disputed_false=int((valid&~expected).sum()),
                disputed_unknown=int((~valid).sum()),visible_instance_outside_union=int((target&scene_known&~result['union']&labeled).sum()),
                only_one_support=int((result['support']==1).sum()),lseg_scored=int((result['pixel_count']>0).sum()),
                lseg_repeat=int((result['pixel_count']>=2).sum()),odise_scored=int((result['odise_count']>0).sum()),
                edits=dict(added=int(gain.sum()),added_true=int((gain&expected).sum()),added_false=int((gain&valid&~expected).sum()),
                           removed=int(lost.sum()),removed_true=int((lost&expected).sum()),
                           removed_false=int((lost&valid&~expected).sum())),
                competitor_classes=dict(Counter(names.get(int(k),'unknown') for k in truth[ids][valid&~expected])),
                mask_scores=masks,matching=voted_targets,same_domain=compare_scores(result,expected,valid),
                reference_audit=reference_audit(result,truth,chosen),association_audit=association_audit)


def summary(rows):
    usable = [x for x in rows if x['evaluable']]
    def total(keys):
        return {k:sum(x[k] for x in usable) for k in keys}
    fields = ('candidate_union','strict_intersection','core','disputed','disputed_labelled','disputed_true',
              'disputed_false','disputed_unknown','visible_instance_outside_union','only_one_support',
              'lseg_scored','lseg_repeat','odise_scored','matched_views','multi_mask_views','semantic_rescues')
    sums = total(fields)
    arms = {}
    for m in rows[0]['mask_scores']:
        masks = [x['mask_scores'][m] for x in usable]
        t = {k:sum(x[k] for x in masks) for k in ('points','tp','fp','fn')}
        arms[m] = dict(**t,mean_iou=float(np.mean([x['iou'] for x in masks])),
                       point_pooled_iou=t['tp']/max(1,t['tp']+t['fp']+t['fn']))
    edit = sum((Counter(x['edits']) for x in usable),Counter())
    scores = {}
    for k in SCORES:
        subset = [x['same_domain']['scores'][k] for x in usable if k in x['same_domain']['scores']]
        values = [x['auc'] for x in subset if x['auc'] is not None]
        scores[k] = dict(mean_auc=float(np.mean(values)) if values else None,auc_anchors=len(values),
                         **{a:sum(x[a] for x in subset) for a in ('retained','retained_true','retained_false','missed')})
    refs = sum((Counter({k:v for k,v in x['reference_audit'].items() if k!='clean_lseg_auc'})
                for x in usable),Counter())
    associations = {k:sum((Counter(x['association_audit'].get(k,{})) for x in usable),Counter())
                    for k in ('geometry','odise')}
    return dict(anchors=len(rows),evaluated_anchors=len(usable),totals=sums,mask_scores=arms,edits=dict(edit),
                anchors_with_strong_independent_views=sum(x['strong_independent_views']>0 for x in usable),
                strong_matches=sum(x['strong_matches'] for x in usable),
                shared_score_points=sum(x['same_domain']['points'] for x in usable),
                shared_true=sum(x['same_domain']['positive'] for x in usable),score_comparison=scores,
                association_audit=associations,reference_audit=refs,
                exterior_categories=dict(sum((Counter(x['competitor_classes']) for x in usable),Counter()).most_common(15)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--anchor-verified-refs',action='store_true')
    parser.add_argument('--strong-pairs',action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    plan = json.loads((args.run/'plan.json').read_text())
    evidence = args.run/'evidence'
    manifest = json.loads((evidence/'capture.json').read_text())
    with np.load(evidence/'mesh.npz',allow_pickle=False) as mesh:
        xyz = mesh['xyz']
    frames = load_frames(evidence,manifest)
    anchors = select_anchors(frames,plan['anchor_seed'],plan['anchors'])
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    banks = load_pixel_banks(frames,len(xyz),evidence)
    scene_known = banks[3].any(axis=0)
    predictions = []
    for anchor in anchors:
        result = predict(xyz,frames,anchor,banks,args.anchor_verified_refs,args.strong_pairs)
        predictions.append(result)
        print(f'Anchor frame={frames[anchor[0]].name} query={anchor[1]} union={result["union"].sum()} '
              f'core={result["core"].sum()} disputed={len(result["points"])}',flush=True)
    # Neither matching, point scoring, nor the selected decisions have read ground truth.
    scene = plan['scene']
    scene_path = ROOT/'assets/val'/scene
    with np.load(Path('/data/datasets/sonata-v3/validation')/f'{scene}.npz',allow_pickle=False) as reference:
        np.testing.assert_array_equal(xyz,reference['coord'])
    truth,names = load_instance_gt(scene_path,scene,len(xyz))
    rows = []
    out = args.out or args.run
    detail = out/'anchors'
    detail.mkdir(parents=True,exist_ok=True)
    for anchor,result in zip(anchors,predictions):
        row = stats(result,frames,anchor,truth,names,scene_known)
        rows.append(row)
        path = detail/f'{row["frame"]}-{row["query"]}'
        save_json(path.with_suffix('.json'),row)
        np.savez_compressed(path.with_suffix('.npz'),core=np.flatnonzero(result['core']),
                            union=np.flatnonzero(result['union']),disputed=result['points'],
                            truth=truth[result['points']],lseg=result['lseg'],odise=result['odise'],
                            coverage=result['coverage'],camera_support=result['support'],
                            pixel_cameras=result['pixel_count'],
                            **{f'take_{key}': val for key,val in result['outputs'].items()})
    report = dict(scene=scene,frames=len(frames),vertices=len(xyz),visible=int(scene_known.sum()),
                  cameras=banks[0],seconds=time.monotonic()-start,
                  peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                  parameters=dict(core_fraction=CORE_FRACTION,min_overlap=MIN_OVERLAP,
                                  pixel_margin=PIXEL_MARGIN,geometry_threshold=GEOMETRY_THRESHOLD,
                                  anchor_verified_refs=args.anchor_verified_refs,
                                  strong_pairs=args.strong_pairs,
                                  local_neighbors=NEIGHBORS,local_radius_m=NEIGHBOR_RADIUS),
                  **summary(rows))
    save_json(out/'summary.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
