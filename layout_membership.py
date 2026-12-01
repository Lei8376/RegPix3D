"""Use LSeg layout semantics to adjudicate ODISE candidate surface patches."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import torch

from alignment_audit import encode_text
from calibrated_semantics import metadata
from fuse import View, connected_prediction, normalized
from local_edge_cut import owners

LAYOUT = ('wall', 'floor', 'ceiling')
GROUPS = ('A','B','C','D','ShuffleLSeg','ShuffleODISE','GrowEqual')
PAIRS = (('A','GrowEqual'),('B','A'),('C','A'),('D','A'),('D','B'),('D','C'),
         ('D','ShuffleLSeg'),('D','ShuffleODISE'),('D','GrowEqual'))
CONFIG = dict(cell_m=.12, min_patch=8, neighborhood_m=.24, plane_tolerance_m=.025,
              text_margin=.008, minimum_views=2, lseg_cut=.58, odise_cut=.48, joint_cut=.53,
              matched_native_cosine=.72, text_logit_batch=8192)


def text_cosines(features, bank):
    scores = np.empty((len(features), len(bank)), np.float32)
    batch = CONFIG['text_logit_batch']
    start = retries = 0
    while start < len(features):
        stop = min(start+batch,len(features))
        try:
            block = torch.as_tensor(features[start:stop], device='cuda')
            scores[start:stop] = (block @ bank.T).cpu().numpy()
        except torch.OutOfMemoryError:
            if batch <= 32:
                raise
            batch //= 2
            retries += 1
        else:
            start = stop
        finally:
            block = None
        if start < stop:
            torch.cuda.empty_cache()
    return scores, retries


def layout_votes(views, names, text, count):
    categories = sorted({n for names_in_view in names.values() for n in names_in_view} - set(LAYOUT))
    bank = torch.as_tensor(np.stack([text[n] for n in (*LAYOUT, *categories)]), device='cuda')
    observations = np.zeros(count,np.int16)
    lseg = np.zeros((count,len(LAYOUT)),np.int16)
    odise = np.zeros_like(lseg)
    owner_ids = {}
    retries = 0
    def normalized_votes(votes):
        support = np.maximum(observations,1)[:,None]
        return np.where((votes >= CONFIG['minimum_views']) & (3*votes >= 2*support),
                        votes/support,0).astype(np.float32)

    for name, view in views.items():
        observations[view.ids] += 1
        score, downscaled = text_cosines(view.features,bank)
        top = score[:,:len(LAYOUT)].argmax(axis=1)
        alternative = (score[:,len(LAYOUT):].max(axis=1) if categories else
                       np.full(len(score),-1,np.float32))
        wins = score[np.arange(len(score)),top] - alternative >= CONFIG['text_margin']
        lseg[view.ids[wins],top[wins]] += 1
        owner = owners(view)
        owner_ids[name] = owner
        for k,label in enumerate(LAYOUT):
            queries = np.flatnonzero(np.asarray(names[name]) == label)
            odise[view.ids[np.isin(owner,queries)],k] += 1
    return normalized_votes(lseg), normalized_votes(odise), owner_ids, retries


def candidate_votes(row, roi, views, owner_ids):
    positive = np.zeros(len(roi),np.int16)
    negative = np.zeros_like(positive)
    recognized = np.zeros_like(positive)
    matches = [(m['frame'], m['query_id']) for m in row['associations']]
    embeddings = np.stack([views[f].embeddings[q] for f,q in matches])
    for i,(f,q) in enumerate(matches):
        view = views[f]
        idx = view.lookup[roi]
        pts = np.flatnonzero(idx >= 0)
        labels = owner_ids[f][idx[pts]]
        correct = labels == q
        positive[pts[correct]] += 1
        negative[pts[(labels >= 0) & ~correct]] += 1
        if len(matches) > 1:
            independent = normalized(embeddings.sum(axis=0)-embeddings[i])
            if embeddings[i] @ independent >= CONFIG['matched_native_cosine']:
                recognized[pts[correct]] += 1
    return positive,negative,recognized


def evidence_for_patches(xyz, eligible, outside, lseg, odise, target, protect):
    proposed = np.flatnonzero(eligible)
    exterior = np.flatnonzero(outside)
    minimum = CONFIG['min_patch']
    if len(proposed) < minimum or len(exterior) < 18:
        return []
    # Geometry fixes the candidate patches and their neighbouring plane before scoring either teacher.
    _, tile = np.unique(np.floor(xyz[proposed]/CONFIG['cell_m']).astype(np.int32),
                        axis=0, return_inverse=True)
    tree = cKDTree(xyz[exterior])
    evidence = []
    teacher_scores = np.stack([lseg,odise])
    if target in LAYOUT:
        teacher_scores[:,:,LAYOUT.index(target)] = 0
    order = np.argsort(tile,kind='stable')
    groups = np.split(proposed[order],np.flatnonzero(np.diff(tile[order]))+1)
    for pts in groups:
        if len(pts) < minimum:
            continue
        center = xyz[pts].mean(axis=0)
        distance, index = tree.query(center,k=18)
        within = distance <= CONFIG['neighborhood_m']
        if within.sum() < 12:
            continue
        neighbors = exterior[index[within]]
        plane_center = xyz[neighbors].mean(axis=0)
        _, values, axes = np.linalg.svd(xyz[neighbors]-plane_center,full_matrices=False)
        if values[1] < .025 or values[2] > .40 * values[1]:
            continue
        coplanar = np.abs((xyz[pts]-plane_center)@axes[-1]) <= CONFIG['plane_tolerance_m']
        if coplanar.sum() < minimum or coplanar.mean() < .65:
            continue
        patch = pts[coplanar]
        # Both the disputed surface and its exterior continuation must support the same layout class.
        strengths = np.minimum(teacher_scores[:,patch].mean(axis=1),
                               teacher_scores[:,neighbors].mean(axis=1)).max(axis=1)
        evidence.append((patch, *map(float,strengths), float(protect[patch].mean())))
    return evidence


def remove_patches(score, hypothesis, graph, known, core, patches, must_keep):
    # Try each high-risk patch independently so one brittle connector cannot veto the whole mask.
    hard = hypothesis
    ranked = sorted((ids for ids,*_ in patches if score[ids[0]] < .5),
                    key=lambda ids: float(score[ids[0]]))
    for ids in ranked:
        trial = hard.copy()
        trial[ids] = False
        linked = connected_prediction(graph,core,known,trial,.5)
        detached = trial & ~linked
        if (detached & must_keep).any() or detached.sum() > max(8,len(ids)//4):
            score[ids] = np.maximum(score[ids],.5)
            continue
        hard = linked
    score[hard] = np.maximum(score[hard],.5)
    score[known & ~hard] = np.minimum(score[known & ~hard],np.nextafter(np.float32(.5),np.float32(0)))
    score[~known] = np.nan
    return hard,score


def run_scene(scene, item, args, names, text, rng):
    source = args.base/f'{scene}_geometry.npz'
    (args.out/source.name).symlink_to(source.resolve())
    with np.load(source) as geometry:
        xyz,edges = geometry['xyz'],geometry['edges']
    u,v = edges.T
    graph = csr_matrix((np.ones(2*len(u),bool),(np.r_[u,v],np.r_[v,u])),shape=(len(xyz),len(xyz)))
    views = {f:View.load(scene,f,len(xyz),args.projections,args.lseg,None) for f in item['frames']}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    lseg,odise,owners_by_view,retries = layout_votes(views,names,text,len(xyz))
    stats = dict(cuda_seconds=time.monotonic()-start,cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 cuda_retries=retries, lseg_layout_vertices=(lseg>0).sum(axis=0).tolist(),
                 odise_layout_vertices=(odise>0).sum(axis=0).tolist(), candidates=[])
    folder = args.out/scene
    folder.mkdir()
    for row in item['candidates']:
        name = f"{row['candidate']}.npz"
        with np.load(args.base/scene/name) as d:
            arrays = {field:d[field] for field in ('roi','known','core','anchor','hard_GrowEqual','soft_GrowEqual')}
        roi,known,core,old,prior = (arrays[k] for k in
                                    ('roi','known','core','hard_GrowEqual','soft_GrowEqual'))
        xyz_roi = xyz[roi]
        adjacency = graph[roi][:,roi]
        pos,neg,recognition = candidate_votes(row,roi,views,owners_by_view)
        proposal = known & (old | (pos >= 2) | ((pos >= 1) & (prior >= 1/3.)))
        wide = connected_prediction(adjacency,core,known,proposal,.5)
        wide_score = np.where(wide,np.maximum(.515,prior),np.minimum(.18,prior)).astype(np.float32)
        wide_score[wide & ~np.isfinite(wide_score)] = .515
        wide_score[~known] = np.nan
        old_score = np.where(old,np.maximum(.5,prior),np.minimum(prior,np.nextafter(np.float32(.5),0,dtype=np.float32)))
        arrays.update(hard_A=wide,soft_A=wide_score,soft_GrowEqual=old_score)
        protected = (recognition >= 2) & ((2*pos) >= 3*(neg+1))
        disputed = wide & ~core & ((neg > 0) | (pos <= 1))
        exterior = known & ~wide & (neg > 0) & (pos == 0)
        target = names[row['anchor_frame']][row['anchor_query']]
        evidence = evidence_for_patches(xyz_roi,disputed,exterior,lseg[roi],odise[roi],target,protected)
        editable = np.zeros(len(roi),bool)
        risks = {g:np.zeros(len(roi),np.float32) for g in GROUPS[1:-1]}
        if evidence:
            scores = np.array([record[1:] for record in evidence])
            l, o, protect = scores.T
            permutation = rng.permutation(len(evidence))
            def joint(ls,od,preserve):
                return .85*ls + .35*od - .45*preserve
            values = (l,o,joint(l,o,protect),joint(l[permutation],o,protect),
                      joint(l,o[permutation],protect[permutation]))
            thresholds = (CONFIG['lseg_cut'],CONFIG['odise_cut']) + (CONFIG['joint_cut'],)*3
            for (group,risk), values_for_group, threshold in zip(risks.items(),values,thresholds):
                for (ids,*_), val in zip(evidence,values_for_group):
                    risk[ids] = val
                    editable[ids] = True
                # Make the fixed patch threshold the .5 iso-score, and keep graded margins nearby.
                candidate = wide_score.copy()
                candidate[editable] = .5 + .25*(threshold-risk[editable])
                must_keep = core | (protected & ~editable)
                hard, soft = remove_patches(candidate,wide,adjacency,known,core,evidence,must_keep)
                arrays[f'hard_{group}'], arrays[f'soft_{group}'] = hard,soft
        else:
            for group in risks:
                arrays[f'hard_{group}'], arrays[f'soft_{group}'] = wide,wide_score
        arrays['layout_editable'] = editable
        arrays['layout_risk_LSeg'] = risks['B']
        arrays['layout_risk_ODISE'] = risks['C']
        arrays['layout_risk_fusion'] = risks['D']
        arrays['layout_risk_shuffle_pixel'] = risks['ShuffleLSeg']
        arrays['layout_risk_shuffle_region'] = risks['ShuffleODISE']
        arrays['odise_protection'] = protected
        stats['candidates'].append(dict(candidate=row['candidate'],odise_label=target,patches=len(evidence),
                                        editable=int(editable.sum()),protected=int((protected & editable).sum()),
                                        wide_added=int((wide & ~old).sum()),
                                        removed={g:int((wide & ~arrays[f'hard_{g}']).sum()) for g in risks}))
        np.savez_compressed(folder/name,**arrays)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','projections','lseg','out'):
        parser.add_argument(f'--{arg}',type=Path,required=True)
    parser.add_argument('--scene', action='append')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is required for the LSeg text logits')
    manifest = json.loads((args.base/'manifest.json').read_text())
    if args.scene:
        manifest['scenes'] = {scene:manifest['scenes'][scene] for scene in args.scene}
    scene_names = {scene:metadata(scene,item) for scene,item in manifest['scenes'].items()}
    vocabulary = sorted(set(LAYOUT) | {n for names in scene_names.values() for ls in names.values() for n in ls})
    start = time.monotonic()
    text = encode_text(vocabulary)
    manifest['mode'] = 'Full-view ODISE proposal with local LSeg layout rejection and ODISE identity protection'
    manifest['layout_config'] = CONFIG
    manifest['layout_classes'] = LAYOUT
    manifest['text_vocabulary'] = vocabulary
    args.out.mkdir()
    summary = {}
    for scene,item in manifest['scenes'].items():
        rng = np.random.default_rng(22117+int(scene[5:9]))
        info = run_scene(scene,item,args,scene_names[scene],text,rng)
        summary[scene] = info
        print(scene,info['lseg_layout_vertices'],sum(r['patches'] for r in info['candidates']),
              {g:sum(r['removed'][g] for r in info['candidates']) for g in GROUPS[1:-1]},flush=True)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'layout-diagnostics.json').write_text(json.dumps(dict(scenes=summary,seconds=time.monotonic()-start)))


if __name__ == '__main__':
    main()
