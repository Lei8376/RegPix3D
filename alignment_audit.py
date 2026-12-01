"""Compare SAS-inspired text alignment with native ODISE votes on fixed pilot candidates."""

import argparse
import json
from pathlib import Path

import clip
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
import torch

from audit_inputs import region_metadata
from evaluate import labels_for_scene
from fuse import View, connected_prediction, normalized, weighted_votes
from project import ROOT

BASE = Path('final-cache-fusion')
PROJECTIONS = Path('final-projection')
MESH = Path('mesh')
ARMS = ('Text', 'Cross', 'CrossShuffled', 'TextShuffled', 'TextConstant')
BOUNDARY_ARMS = ('NativeHalf', 'NativeTextBoundary', 'NativeHybridBoundary',
                 'NativeHybridBoundaryShuffled', 'TextHybridBoundary')
REGION_ARMS = ('ObservedEqual', 'ObservedNative', 'ObservedText',
               'ObservedTextShuffled', 'ObservedTextConstant')
SCORE_NAMES = ('native', 'shared_text', 'LSeg_pool', 'cross')


def encode_text(labels):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = clip.load('ViT-B/32', device=device, jit=False)
    output = {}
    with torch.inference_mode():
        for label in labels:
            prompts = [label, f'a photo of a {label}', f'a photo of the {label}']
            tokens = clip.tokenize(prompts).to(device)
            z = normalized(model.encode_text(tokens).float().cpu().numpy())
            output[label] = normalized(z.mean(axis=0))
    return output


def get_region_features(scene, frame, view, text, projections=PROJECTIONS):
    path = ROOT / 'odise_features' / scene / f'{frame}_odise.npz'
    with np.load(path, allow_pickle=False) as data:
        masks = data['masks']
    with np.load(projections / f'{scene}_{frame}_projection.npz', allow_pickle=False) as data:
        u, v = np.rint(data['uv']).astype(int).T
    names = [m['category_name'] for m in region_metadata(path)]
    texts = np.array([text[name] for name in names], dtype=np.float32).reshape(-1, 512)
    pooled = np.zeros_like(texts)
    for index, mask in enumerate(masks):
        inner = binary_erosion(mask, iterations=2)[v, u]
        pixels = inner if inner.sum() >= 20 else view.masks[index]
        if pixels.any():
            pooled[index] = normalized(view.features[pixels].mean(axis=0))
    return texts, pooled, names


def score(a, i, b, j, views, regions):
    t, p, _ = regions[a]
    u, q, _ = regions[b]
    native = views[a].embeddings[i] @ views[b].embeddings[j]
    return np.array([native, t[i] @ u[j], p[i] @ q[j], .5 * (t[i] @ q[j] + u[j] @ p[i])])


def text_boundary_scores(roi, band, outer, associations, views, regions, anchor, query, shuffled):
    # Text is shared across teachers; the spatial roles remain tied to the original masks.
    total = np.zeros(len(roi), np.float32)
    counts = np.zeros(len(roi), np.int16)
    positive = np.zeros(len(roi), np.int16)
    anchor_text, _, names = regions[anchor]
    anchor_name = names[query]
    foreground = shuffled[anchor][query] if shuffled is not None else anchor_text[query]
    for match in associations:
        frame = match['frame']
        view = views[frame]
        labels, _, names = regions[frame]
        lookup = view.lookup[roi]
        outer_visible = outer & (lookup >= 0)
        band_visible = band & (lookup >= 0)
        if not outer_visible.any() or not band_visible.any():
            continue
        support = view.masks[:, lookup[outer_visible]].sum(axis=1)
        other = np.flatnonzero((support >= 16) & (np.asarray(names) != anchor_name))
        other = other[other != match['query_id']]
        if not len(other):
            continue
        f = view.features[lookup[band_visible]]
        rivals = shuffled[frame][other] if shuffled is not None else labels[other]
        margin = (f @ foreground - (f @ rivals.T).max(axis=1)) / 2
        total[band_visible] += margin
        counts[band_visible] += 1
        positive[band_visible] += margin > 0
    agreement = np.maximum(positive, counts - positive)
    reliable = (counts >= 2) & (3 * agreement >= 2 * counts)
    delta = np.zeros_like(total)
    delta[reliable] = total[reliable] / counts[reliable]
    return delta, int(reliable.sum())


def masks_and_alignment(scene, item, texts, out, cfg, seed):
    directory = out / scene
    directory.mkdir()
    path = BASE / f'{scene}_geometry.npz'
    (out / path.name).symlink_to(path.resolve())
    with np.load(path) as g:
        xyz, edges = g['xyz'], g['edges']
    a, b = edges.T
    graph = csr_matrix((np.ones(2*len(a)), (np.r_[a,b],np.r_[b,a])), shape=(len(xyz),len(xyz)))
    views = {name: View.load(scene, name, len(xyz), PROJECTIONS, Path('lseg'), None)
             for name in item['frames']}
    regions = {name: get_region_features(scene, name, view, texts) for name, view in views.items()}
    perms = {name:seed.permutation(len(view.masks)) for name, view in views.items()}
    all_pairs = []
    reliable_boundary_points = 0
    matches_total = 0
    band_points = 0
    shuffled_text = {name:values[0][perms[name]] for name,values in regions.items()}
    for row in item['candidates']:
        with np.load(BASE / scene / f"{row['candidate']}.npz", allow_pickle=False) as source:
            cache = dict(source)
        roi, core, known = (cache[key] for key in ('roi','core','known'))
        a, i = row['anchor_frame'], row['anchor_query']
        observed, region_observed, votes, native_weights = [], [], [], []
        weights = {arm: [] for arm in ARMS}
        anchor_on_roi = np.isin(roi, cache['anchor'], assume_unique=True)
        for match in row['associations']:
            b, j = match['frame'], match['query_id']
            rows = views[b].lookup[roi]
            valid = rows >= 0
            values = np.zeros(len(roi), np.float32)
            values[valid] = views[b].scores[j, rows[valid]]
            observed.append(valid)
            votes.append(values)
            explained = np.zeros(len(roi), bool)
            explained[valid] = views[b].masks[:, rows[valid]].any(axis=0)
            region_observed.append(explained)
            native_weights.append(match['weight'])
            native, t, p, cross = score(a, i, b, j, views, regions)
            _, shuffled_label, _, shuffled_cross = score(a, perms[a][i], b, perms[b][j], views, regions)
            for arm, similarity in zip(ARMS, (t, cross, shuffled_cross, shuffled_label)):
                weights[arm].append(1. if a == b else .25 + .375 * (1 + float(similarity)))
            if a == b:
                continue
            common = valid & (views[a].lookup[roi] >= 0)
            target = anchor_on_roi[common]
            candidate_masks = views[b].masks[:, rows[common]]
            intersection = candidate_masks[:, target].sum(axis=1)
            for option in np.flatnonzero(intersection >= 8):
                all_pairs.append((a, i, b, int(option), j == option,
                                  *map(float,score(a, i, b, option, views, regions))))
        weights['TextConstant'] = weights['Text'].copy()
        if len(weights['Text']) > 1:
            weights['TextConstant'][1:] = [np.mean(weights['Text'][1:])] * (len(weights['Text']) - 1)
        local = graph[roi][:,roi]
        observed, votes = np.array(observed), np.array(votes)
        for arm in ARMS:
            weighted = weighted_votes(votes, observed, weights[arm])
            for group, values in ((arm,weighted),(arm+'_LSeg',weighted+cache['pixel_delta'])):
                values = np.clip(values, 0, 1)
                cache[f'soft_{group}'] = values
                cache[f'hard_{group}'] = connected_prediction(local, core, known, values, cfg['hard_threshold'])
        # Background in the chosen mask casts a negative vote only where a region
        # is actually detected in that view. Missing region evidence is unknown.
        for arm, evidence_weights in zip(REGION_ARMS,
                                         (np.ones(len(votes)), native_weights, weights['Text'],
                                          weights['TextShuffled'], weights['TextConstant'])):
            score_after_abstention = weighted_votes(votes, np.array(region_observed), evidence_weights)
            for group, values in ((arm, score_after_abstention),
                                  (arm+'_LSeg', score_after_abstention + cache['pixel_delta'])):
                values = np.clip(values, 0, 1)
                cache[f'soft_{group}'] = values
                cache[f'hard_{group}'] = connected_prediction(local, core, known, values, cfg['hard_threshold'])
        text_delta, reliable = text_boundary_scores(
            roi, cache['band'], cache['outer'], row['associations'], views, regions, a, i, None)
        wrong_delta, _ = text_boundary_scores(
            roi, cache['band'], cache['outer'], row['associations'], views, regions, a, i, shuffled_text)
        text_delta *= cfg['lambda']
        wrong_delta *= cfg['lambda']
        native_delta = cache['pixel_delta']
        hypotheses = (cache['soft_C'] + .5 * native_delta, cache['soft_C'] + text_delta,
                      cache['soft_C'] + .5 * (native_delta + text_delta),
                      cache['soft_C'] + .5 * (native_delta + wrong_delta),
                      cache['soft_Text'] + .5 * (native_delta + text_delta))
        for name, values in zip(BOUNDARY_ARMS, hypotheses):
            values = np.clip(values, 0, 1)
            cache[f'soft_{name}'] = values
            cache[f'hard_{name}'] = connected_prediction(local, core, known, values, cfg['hard_threshold'])
        reliable_boundary_points += reliable
        band_points += int(cache['band'].sum())
        matches_total += len(row['associations']) - 1
        np.savez_compressed(directory / f"{row['candidate']}.npz", **cache)
    return views, all_pairs, dict(text_boundary_reliable_points=reliable_boundary_points,
                                 band_points=band_points, matched_nonanchor_views=matches_total)


def evaluate_correspondence(scene, views, pairs):
    # Read labels only during evaluation, after masks have been written.
    with np.load(BASE / f'{scene}_geometry.npz') as data:
        xyz = data['xyz']
    labels = labels_for_scene(MESH, scene, xyz)[0]['instance']
    ids = {}
    for frame, v in views.items():
        for index, mask in enumerate(v.masks):
            observed = labels[v.ids[mask]]
            annotated = observed[observed >= 0]
            if len(annotated) < 20:
                continue
            counts = np.bincount(annotated)
            if counts.max() >= .6 * len(annotated):
                ids[frame,index] = int(counts.argmax())
    valid = [(ids[a,i] == ids[b,j], chosen, *scores) for a,i,b,j,chosen,*scores in pairs
             if (a,i) in ids and (b,j) in ids]
    y = np.array([row[0] for row in valid], dtype=bool)
    x = np.array([row[2:] for row in valid])
    n,m = int(y.sum()),int((~y).sum())
    return dict(pairs=len(y), same_instance=n, different_instance=m,
                selected=len([r for r in valid if r[1]]),
                selected_different_instance=len([r for r in valid if r[1] and not r[0]]),
                auc={name:float((rankdata(x[:,i])[y].sum()-n*(n+1)/2)/(n*m))
                     for i,name in enumerate(SCORE_NAMES)} if n and m else {})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir()
    manifest=json.loads((BASE/'manifest.json').read_text())
    names={x['category_name'] for scene,payload in manifest['scenes'].items() for frame in payload['frames']
           for x in region_metadata(ROOT/'odise_features'/scene/f'{frame}_odise.npz')}
    text=encode_text(sorted(names))
    results={}
    seed=np.random.default_rng(56789)
    for scene,item in manifest['scenes'].items():
        views,pairs,diagnostics=masks_and_alignment(scene,item,text,args.out,manifest['config'],seed)
        results[scene]=dict(evaluate_correspondence(scene,views,pairs),**diagnostics)
        print(scene,results[scene],flush=True)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'correspondence.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
