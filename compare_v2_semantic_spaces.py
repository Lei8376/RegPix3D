"""Compare a single V2 semantic target in two pretrained CLIP spaces."""

import argparse
import json
from pathlib import Path
import re
import time

import clip
import numpy as np
from scipy import linalg
from scipy.sparse import csr_matrix
import torch
from torchvision.models import ViT_B_32_Weights


DATA = Path('/data/datasets/sonata-v1')
ARCHIVE = DATA / 'archive/pseudo-target-fullview-v1'
FULL = DATA / 'checkpoints/full'
WEIGHTS = DATA / 'pretrained/odise'
COHORTS = (('', 'viewcap-all-grow'), ('-extra', 'target-refine-extra-grow'))
PROMPTS = ('{}', 'a photo of a {}.', 'a {} in a scene.')
ANCHOR_PROMPTS = ('{}', 'a photo of a {}.', 'a close-up of a {}.', 'a {} in the distance.')
LS_WEIGHTS = (.25, .5, .75)
CORE = .8
MIN_CORE = 16


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-10)


def core_means(pixel, indices, owner, soft, known, uncertain, groups):
    group = owner[indices]
    keep = (group >= 0) & (soft[indices] >= CORE) & known[indices] & ~uncertain[indices]
    group = group[keep]
    selector = csr_matrix((np.ones(len(group), np.float32), (group, np.arange(len(group)))),
                          shape=(groups, len(group)))
    vectors = selector @ pixel[keep].astype(np.float32)
    return unit(vectors), np.bincount(group, minlength=groups) >= MIN_CORE


def train_pairs(files):
    pixel, region = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            odise = z['group_clip'].astype(np.float32)
            lseg, valid = core_means(z['pixel'], z['pixel_idx'], z['owner'], z['soft'],
                                     z['known'], z['uncertain'], len(odise))
        valid &= (np.linalg.norm(lseg, axis=1) > .9) & (np.linalg.norm(odise, axis=1) > 1e-6)
        pixel.append(lseg[valid])
        region.append(unit(odise[valid]))
    return np.concatenate(pixel), np.concatenate(region)


def prompt_anchors(eval_names):
    terms = [re.escape(n.casefold()) for n in set(eval_names)]
    exclude = re.compile(r'(?<!\w)(?:' + '|'.join(terms) + r')(?!\w)')
    classes = ViT_B_32_Weights.DEFAULT.meta['categories']
    return sorted({name for name in classes if not exclude.search(name.casefold())})


@torch.inference_mode()
def encode(checkpoint, phrases, batch=64):
    model, _ = clip.load(checkpoint, device='cuda', jit=False)
    tokens = clip.tokenize(phrases)
    vectors = [model.encode_text(x.cuda()).float().cpu().numpy() for x in tokens.split(batch)]
    del model
    torch.cuda.empty_cache()
    return np.concatenate(vectors)


def raw_query_features(vectors, classes):
    templates = vectors.reshape(len(PROMPTS), classes, -1)
    norm = np.linalg.norm(templates, axis=2, keepdims=True)
    mean = (templates / norm.clip(min=1e-10)).mean(0)
    return unit(mean) * norm.mean(0)


def build_banks(names, anchors):
    prompts = [p.format(n) for p in PROMPTS for n in names]
    calibration = [p.format(n) for p in ANCHOR_PROMPTS for n in anchors]
    all_text = prompts + calibration
    raw_b = encode('ViT-B/32', all_text)
    raw_l = encode(str(WEIGHTS / 'ViT-L-14-336px.pt'), all_text)
    state = torch.load(WEIGHTS / 'odise-caption.pth', map_location='cpu',
                       mmap=True, weights_only=False)['model']
    weight = state['word_head.text_proj.weight'].float().numpy().copy()
    bias = state['word_head.text_proj.bias'].float().numpy().copy()
    queries_b = raw_query_features(raw_b[:len(prompts)], len(names))
    queries_l = raw_query_features(raw_l[:len(prompts)], len(names))
    banks = (unit(queries_b), unit(queries_l), unit(queries_l @ weight.T + bias))
    anchor_b = raw_b[len(prompts):]
    anchor_l = raw_l[len(prompts):]
    anchors = (unit(anchor_b), unit(anchor_l), unit(anchor_l @ weight.T + bias))
    return banks, anchors, weight


def covariance(a, b):
    a0, b0 = a.mean(0), b.mean(0)
    x, y = a-a0, b-b0
    return (x.T @ x) / len(x), (x.T @ y) / len(x), a0, b0


def fit_adapters(visual, text):
    adapters = {}
    for dest, forward in (('b32', False), ('l14', True)):
        x, y = visual if forward else visual[::-1]
        tx, ty = text if forward else text[::-1]
        v_xx, v_xy, v_mean_x, v_mean_y = covariance(x,y)
        t_xx, t_xy, t_mean_x, t_mean_y = covariance(tx,ty)
        for key, xx, xy, x0, y0 in (
                ('visual', v_xx, v_xy, v_mean_x, v_mean_y),
                ('text', t_xx, t_xy, t_mean_x, t_mean_y),
                ('visual_text', .75*v_xx+.25*t_xx, .75*v_xy+.25*t_xy, v_mean_x, v_mean_y)):
            # Each space keeps its native CLIP text basis. Only the other teacher is transformed.
            weight = linalg.solve(xx + .0005 * np.eye(len(xx),dtype=np.float32), xy, assume_a='pos')
            adapters[f'{dest}_{key}'] = (weight, x0, y0)
    return adapters


def apply(bridge, features):
    weight, source_mean, target_mean = bridge
    return unit((features - source_mean) @ weight + target_mean)


def score_adapters(anchor_banks):
    """Express each teacher's standardized auxiliary query scores as one CLIP vector."""
    sources = tuple(a-a.mean(0) for a in anchor_banks)
    n = len(sources[0])
    covariances = tuple(a.T@a/n for a in sources)
    _, vectors = linalg.eigh(covariances[1])
    destinations = {'b32_512': (0, np.eye(512,dtype=np.float32)),
                    'l14_768': (1, np.eye(768,dtype=np.float32))}
    for dim in (256,384,512):
        destinations[f'l14_{dim}'] = (1, vectors[:, -dim:][:, ::-1].copy())
    maps = {}
    for name,(dest,axes) in destinations.items():
        query = sources[dest] @ axes
        regularized = query.T@query/n + .0001*np.eye(query.shape[1],dtype=np.float32)
        weights = tuple(linalg.solve(regularized, query.T@a/n, assume_a='pos').T
                        for a in sources)
        if axes.shape[0] == axes.shape[1]:
            weights = tuple(axes if i == dest else w for i,w in enumerate(weights))
        maps[name] = dest,axes,weights
    return maps,covariances


def load_validation(path, suffix, geometry):
    with (np.load(path, allow_pickle=False) as z,
          np.load(ARCHIVE / f'full-view-mask-refine{suffix}' / path.name, allow_pickle=False) as shape,
          np.load(DATA / 'cache/full/val' / path.name, allow_pickle=False) as val,
          np.load(ARCHIVE / 'inputs' / geometry / f'{path.stem}_geometry.npz', allow_pickle=False) as geo):
        xyz = geo['xyz']
        if any(not np.array_equal(xyz, val[key]) for key in ('coord', 'coord200') if key in val):
            raise ValueError(f'{path.stem}: vertex order mismatch')
        owner, soft, known, uncertain = (shape[k] for k in ('dual','soft_dual','known','uncertain_dual'))
        region = z['centroids'].astype(np.float32)
        lseg, valid = core_means(z['pixel200'], np.flatnonzero(z['strict']), owner,
                                 soft, known, uncertain, len(region))
        odise, native = unit(region[:, :768]), unit(region[:, 768:])
        valid &= (np.linalg.norm(lseg,axis=1) > .9) & (np.linalg.norm(odise,axis=1) > .9)
        keep = known & ~uncertain & (owner >= 0) & valid[owner.clip(min=0)]
        truth = {n: val['truth'+n] for n in ('20','200')}
    hist = {}
    for n,y in truth.items():
        count = int(n)
        use = keep & (y >= 0)
        index = owner[use]*count+y[use]
        hist[n] = np.bincount(index,minlength=len(region)*count).reshape(len(region),count)
    return lseg, odise, native, hist


def standardize(x):
    return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(min=.01)


def predictions(lseg, odise, native, banks, adapters, basis, native_projection, score_maps, variances):
    text_b, text_l, text_native = banks
    lseg_score, clip_score, native_score = lseg @ text_b.T, odise @ text_l.T, native @ text_native.T
    lift = unit(native @ native_projection)
    native_mix = unit(.65*odise+.35*lift)
    gain = float(np.clip((len(text_b)/40.)**1.55, .30,4.))
    yield 'lseg_native_b32', lseg_score
    yield 'odise_native_l14', clip_score
    yield 'odise_native_256', native_score
    yield 'odise_l14_plus_lifted_native', native_mix @ text_l.T
    yield 'separate_space_score_fusion', standardize(lseg_score) + gain*(.65*standardize(clip_score)+.35*standardize(native_score))
    features = (lseg,odise,native)
    scaled = tuple(x/np.sqrt(np.einsum('ij,ij->i',x@cov,x).clip(min=.0001))[:,None]
                   for x,cov in zip(features,variances))
    for label,(dest,axes,weights) in score_maps.items():
        px,oc,on = (z@w for z,w in zip(scaled,weights))
        query = banks[dest] @ axes
        od = .65*oc+.35*on
        yield f'score_{label}_odise_only', od @ query.T
        for region_weight in (1,2,3,4):
            yield f'score_{label}_fixed_odise{region_weight}', (px+region_weight*od) @ query.T
        yield f'score_{label}_v1_gain', (px+gain*od) @ query.T
    for label, bridge in adapters.items():
        in_b = label.startswith('b32')
        left, right = (lseg, apply(bridge, odise)) if in_b else (apply(bridge,lseg), odise)
        text = text_b if in_b else text_l
        yield f'{label}_mapped_only', (right if in_b else left) @ text.T
        for weight in LS_WEIGHTS:
            fused = unit(weight*left + (1-weight)*right)
            yield f'{label}_lseg{weight:.2f}', fused @ text.T
        if not in_b:
            fused = unit(.25*left+.75*native_mix)
            yield f'{label}_lifted_native_lseg0.25', fused @ text_l.T
            for dim in (256,384,512):
                axes = basis[:,:dim]
                fused = unit(.25*left+.75*right)
                yield f'{label}_lseg0.25_compressed{dim}', unit(fused@axes) @ unit(text_l@axes).T


def confusion(scores, histogram):
    pred = scores.argmax(1)
    count = histogram.shape[1]
    return np.stack((histogram.sum(0),
                     np.bincount(pred,weights=histogram.sum(1),minlength=count).astype(np.int64),
                     np.bincount(pred,weights=histogram[np.arange(len(pred)),pred],minlength=count).astype(np.int64)))


def metrics(counts, subsets):
    gt,pred,tp = counts
    result = {}
    for name, sel in subsets.items():
        valid = sel & (gt > 0)
        result[name] = dict(mIoU=float(100*np.mean(tp[valid]/(gt+pred-tp)[valid])),
                            mAcc=float(100*np.mean(tp[valid]/gt[valid])),
                            gt_classes=int(valid.sum()),gt_points=int(gt[valid].sum()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-scenes', type=int, default=192)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    files = sorted((DATA/'cache/full/train').glob('*.npz'))
    if not 1 <= args.train_scenes <= len(files):
        p.error('invalid size for the training-scene sample')
    files = [files[i] for i in np.linspace(0,len(files)-1,args.train_scenes,dtype=int)]
    with np.load(FULL/'eval-text-banks.npz',allow_pickle=False) as z:
        names = {key:z['names'+key].tolist() for key in ('20','200')}
        subsets = {'20':{'all':np.ones(20,bool)}, '200':{'all':np.ones(200,bool), **{k:z[k] for k in ('head','common','tail')}}}
    visual = train_pairs(files)
    print(f'Fitted data has {len(visual[0])} visual pairs in {len(files)} train scenes', flush=True)
    anchors = prompt_anchors(names['20']+names['200'])
    banks,text,native_projection = build_banks(names['20']+names['200'],anchors)
    print(f'Encoded {len(text[0])} auxiliary text pairs from {len(anchors)} names', flush=True)
    adapters = fit_adapters(visual,text[:2])
    score_maps,variances = score_adapters(text)
    _,vectors = linalg.eigh(visual[1].T@visual[1])
    basis = vectors[:,::-1].copy()
    counts, scenes = {n:{} for n in names}, []
    for suffix, geometry in COHORTS:
        for path in sorted((ARCHIVE/f'full-view-refined-readout{suffix}'/'targets').glob('*.npz')):
            lseg,odise,native,hist = load_validation(path,suffix,geometry)
            scenes.append(path.stem)
            for n,slice_ in (('20',slice(0,20)),('200',slice(20,None))):
                bank = tuple(v[slice_] for v in banks)
                for key,scores in predictions(lseg,odise,native,bank,adapters,basis,native_projection,
                                              score_maps,variances):
                    row = confusion(scores,hist[n])
                    counts[n][key] = counts[n].get(key,0) + row
    train_names = [path.stem for path in files]
    if set(scenes) & set(train_names) or len(scenes) != 25:
        raise ValueError('unexpected training and validation splits')
    results = {n:{k:metrics(c,subsets[n]) for k,c in methods.items()} for n,methods in counts.items()}
    report = dict(train_scenes=train_names, val_scenes=scenes, visual_pairs=len(visual[0]),
                  text_anchor_names=anchors,text_pair_count=len(text[0]),query_templates=PROMPTS,
                  anchor_templates=ANCHOR_PROMPTS,
                  domain='same labelled, reliable V1 mask points with both teachers',
                  seconds=time.monotonic()-start, gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  metrics=results, counts={n:{k:v.tolist() for k,v in a.items()} for n,a in counts.items()})
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    state = {f'{key}_{name}':value for key,bridge in adapters.items()
             for name,value in zip(('weight','source_mean','target_mean'),bridge)}
    state.update({f'score_variance_{k}':v for k,v in zip(('lseg','clip','native'),variances)})
    for key,(dest,axes,weights) in score_maps.items():
        state[f'score_{key}_axes'] = axes
        state.update({f'score_{key}_{name}':weight
                      for name,weight in zip(('lseg','clip','native'),weights)})
    np.savez(args.out/'adapters.npz', **state, l14_basis=basis, native_to_l14=native_projection)
    for key,m in results['200'].items():
        print(key,f"{results['20'][key]['all']['mIoU']:.2f}",*[f"{v['mIoU']:.2f}" for v in m.values()])


if __name__ == '__main__':
    main()
