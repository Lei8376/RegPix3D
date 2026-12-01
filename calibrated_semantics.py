"""Fit class-agnostic LSeg region evidence using only confident multi-view shape votes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from alignment_audit import encode_text
from audit_inputs import region_metadata
from fuse import View, connected_prediction, normalized
from project import ROOT

KEEP = ('A','B','C','D','C_shuffled','D_shuffled','GrowEqual','GrowText')
ARMS = ('RidgeEqual','RidgeText','RidgeShuffled','TextMargin','TextMarginShuffled',
        'HybridEqual','HybridText','HybridShuffled','RidgeTextSoft','SpatialText','TextMarginEqual')


def metadata(scene, item):
    return {frame:[r['category_name'] for r in region_metadata(ROOT/'odise_features'/scene/f'{frame}_odise.npz')]
            for frame in item['frames']}


def pool_views(views, count):
    summed = np.zeros((count,512), np.float32)
    support = np.zeros(count,np.uint8)
    for view in views.values():
        summed[view.ids] += view.features
        support[view.ids] += 1
    ids = np.flatnonzero(support)
    mean = np.zeros(512, np.float32)
    scale = np.ones(512, np.float32)
    if len(ids):
        # Scene-wide diagonal whitening uses no segmentation labels.
        summed[ids] = normalized(summed[ids])
        mean = summed[ids].mean(axis=0)
        scale = np.sqrt(.5*summed[ids].var(axis=0)+.5/512)
    return summed, mean, scale


def collect_votes(row, roi, views, names):
    pos = np.zeros(len(roi),np.uint8)
    neg = np.zeros_like(pos)
    rival = Counter()
    target = names[row['anchor_frame']][row['anchor_query']]
    for match in row['associations']:
        frame, query = match['frame'],match['query_id']
        view = views[frame]
        index = view.lookup[roi]
        visible = index >= 0
        detected = view.masks[:,index[visible]]
        foreground = detected[query]
        pos[visible] += foreground
        neg[visible] += (~foreground)&detected.any(axis=0)
        rival.update({name:int(n) for name,n in zip(names[frame],detected[:,~foreground].sum(axis=1))
                      if name != target and n >= 8})
    return pos,neg,target,rival


def partition(xyz, ids, rng):
    # Separate reference and calibration points by 5 cm spatial cells.
    origin = np.floor(xyz[ids]/.05).astype(np.int64)
    cell = np.unique(origin,axis=0,return_inverse=True)[1]
    selected = rng.random(cell.max()+1) < .25
    fit, cal = ids[~selected[cell]],ids[selected[cell]]
    if len(fit) > 384:
        fit = rng.choice(fit,384,replace=False)
    if len(cal) > 384:
        cal = rng.choice(cal,384,replace=False)
    return fit,cal


def calibrate(raw, cal_fg, cal_bg, uncertain):
    positive, negative = raw[cal_fg],raw[cal_bg]
    n,m = len(positive),len(negative)
    ranks = rankdata(np.r_[positive,negative])
    auc = (ranks[:n].sum()-n*(n+1)/2)/(n*m)
    evidence = np.zeros(len(raw),np.float32)
    a,b = np.median(positive),np.median(negative)
    if auc >= .70 and a > b:
        evidence[uncertain] = np.clip(2*(raw[uncertain]-(a+b)/2)/(a-b),-1,1)
    return evidence, float(auc)


def estimate(xyz, image_features, transform, pos, neg, uncertain, category, rivals, text, rng):
    fg = np.flatnonzero((pos >= 2) & (neg == 0))
    bg = np.flatnonzero((neg >= 1) & (pos == 0))
    zero = np.zeros(len(xyz),np.float32)
    if not uncertain.any() or min(len(fg),len(bg)) < 32:
        return zero,zero,zero,0.,0.
    # Prefer nearby counterexamples that do not trivially differ by location.
    boundary = np.flatnonzero(uncertain)
    pos_dist = cKDTree(xyz[boundary]).query(xyz[fg])[0]
    neg_dist = cKDTree(xyz[boundary]).query(xyz[bg])[0]
    near_fg, near_bg = fg[pos_dist <= .25],bg[neg_dist <= .25]
    if min(len(near_fg),len(near_bg)) >= 32:
        fg,bg = near_fg,near_bg
    fit_fg, cal_fg = partition(xyz,fg,rng)
    fit_bg, cal_bg = partition(xyz,bg,rng)
    if min(len(fit_fg),len(fit_bg),len(cal_fg),len(cal_bg)) < 8:
        return zero,zero,zero,0.,0.
    center, scale = transform
    x = ((image_features-center)/scale).astype(np.float32,copy=False)
    f,b = x[fit_fg],x[fit_bg]
    p,n = f.mean(axis=0),b.mean(axis=0)
    # Shared shrinkage of the local within-side covariance.
    f -= p
    b -= n
    covariance = .5*(f.T@f/len(f)+b.T@b/len(b))
    covariance.flat[::covariance.shape[0]+1] += .25
    direction = solve(covariance,p-n,assume_a='pos',check_finite=False)
    raw = x@direction
    ridge, auc_r = calibrate(raw,cal_fg,cal_bg,uncertain)

    lang = zero
    auc_t = 0.
    strongest = [name for name, count in rivals.most_common(6) if count >= 16]
    if strongest:
        competition = image_features@np.column_stack([text[name] for name in strongest])
        raw = image_features@text[category]-competition.max(axis=1)
        lang,auc_t = calibrate(raw,cal_fg,cal_bg,uncertain)
    spatial = zero.copy()
    dpos = cKDTree(xyz[fit_fg]).query(xyz[boundary])[0]
    dneg = cKDTree(xyz[fit_bg]).query(xyz[boundary])[0]
    spatial[boundary] = np.clip((dneg-dpos)/.10,-1,1)
    return ridge,lang,spatial,auc_r,auc_t


def shuffled(signal, mask, indices):
    out = signal.copy()
    out[mask] = signal[indices]
    return out


def soft_to_mask(graph, core, known, prior, correction, strength):
    score = np.clip(prior+strength*correction,0,1)
    return score,connected_prediction(graph,core,known,score,.5)


def run_scene(scene, item, args, text, names, rng):
    source = args.base/f'{scene}_geometry.npz'
    (args.out/source.name).symlink_to(source.resolve())
    with np.load(source,allow_pickle=False) as g:
        xyz,edges = g['xyz'],g['edges']
    i,j = edges.T
    graph = csr_matrix((np.ones(2*len(i),np.float32),(np.r_[i,j],np.r_[j,i])),
                       shape=(len(xyz),len(xyz)))
    views = {f:View.load(scene,f,len(xyz),args.projections,args.lseg,None) for f in item['frames']}
    pooled,center,scale = pool_views(views,len(xyz))
    folder = args.out/scene
    folder.mkdir()
    stats = []
    for row in item['candidates']:
        name = row['candidate']
        with np.load(args.base/scene/f'{name}.npz',allow_pickle=False) as data:
            arrays = {k:data[k] for k in ('roi','anchor','core','known','added')}
            arrays.update({f'hard_{g}':data[f'hard_{g}'] for g in KEEP})
            equal,prior = (data[f'soft_{g}'] for g in ('GrowEqual','GrowText'))
        roi,core,known = (arrays[k] for k in ('roi','core','known'))
        local_graph = graph[roi][:,roi]
        pos,neg,category,rivals = collect_votes(row,roi,views,names)
        uncertain = known & ~core & (equal >= .10) & (equal <= .90)
        ridge,lang,spatial,auc_r,auc_t = estimate(
            xyz[roi],pooled[roi],(center,scale),pos,neg,uncertain,category,rivals,text,rng)
        hybrid = (ridge+lang)/2 if auc_r>=.70 and auc_t>=.70 else ridge+lang
        permutation = rng.permutation(np.flatnonzero(uncertain))
        fake_ridge,fake_lang,fake_hybrid = [shuffled(s,uncertain,permutation) for s in (ridge,lang,hybrid)]
        arms = [(equal,ridge,.25),(prior,ridge,.25),(prior,fake_ridge,.25),
                (prior,lang,.25),(prior,fake_lang,.25),(equal,hybrid,.25),(prior,hybrid,.25),
                (prior,fake_hybrid,.25),(prior,ridge,.10),(prior,spatial,.25),(equal,lang,.25)]
        for group,(base,evidence,strength) in zip(ARMS,arms):
            if args.text_only and group not in ('TextMargin','TextMarginShuffled','TextMarginEqual'):
                continue
            score,hard = soft_to_mask(local_graph,core,known,base,evidence,strength)
            arrays[f'soft_{group}'] = score
            arrays[f'hard_{group}'] = hard
        arrays.update(soft_GrowEqual=equal,soft_GrowText=prior,ridge_evidence=ridge,
                      language_evidence=lang,hybrid_evidence=hybrid)
        np.savez_compressed(folder/f'{name}.npz',**arrays)
        stats.append(dict(candidate=name,ridge_auc=auc_r,language_auc=auc_t,
                          ridge_scored=int(np.count_nonzero(ridge)),language_scored=int(np.count_nonzero(lang)),
                          ambiguous=int(uncertain.sum())))
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--projections',type=Path,required=True)
    parser.add_argument('--lseg',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--text-only', action='store_true')
    args=parser.parse_args()
    start=time.monotonic()
    args.out.mkdir()
    manifest=json.loads((args.base/'manifest.json').read_text())
    manifest['mode']='Class-agnostic LSeg calibration from multi-view shape agreement'
    manifest['semantic_arms'] = (['TextMargin','TextMarginShuffled','TextMarginEqual']
                                 if args.text_only else list(ARMS))
    names = {s:metadata(s,item) for s,item in manifest['scenes'].items()}
    vocabulary = {name for scene in names.values() for items in scene.values() for name in items}
    text=encode_text(sorted(vocabulary))
    rng=np.random.default_rng(28917)
    summary={}
    for scene,item in manifest['scenes'].items():
        rows=run_scene(scene,item,args,text,names[scene],rng)
        summary[scene]=rows
        print(scene,len(rows),sum(row['ridge_scored'] for row in rows),sum(row['language_scored'] for row in rows),flush=True)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'calibration.json').write_text(json.dumps(dict(scenes=summary,seconds=time.monotonic()-start),indent=2))


if __name__=='__main__':
    main()
