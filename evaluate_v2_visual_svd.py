"""Evaluate one feature per point on V1 masks, with a visual-only and a class-anchored SVD."""

import argparse
import ast
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as v2
from evaluate_v2_fused_targets import count_class, gpu as cuda, load_scene


ODISE_WEIGHTS = (.65, .35)
ARMS = ('LSeg', 'ODISE', 'Uncompressed', 'Visual768', 'Anchored768')


def objects365(path):
    if path.suffix == '.txt':
        names = path.read_text().splitlines()
    else:
        source = ast.parse(path.read_text())
        dataset = next(n for n in source.body if isinstance(n, ast.ClassDef)
                       and n.name == 'Objects365V2Dataset')
        fields = next(n.value for n in dataset.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'METAINFO' for t in n.targets))
        names = next(ast.literal_eval(v) for k, v in zip(fields.keys, fields.values)
                     if ast.literal_eval(k) == 'classes')
    if len(names) != 365:
        raise ValueError('Unexpected Objects365 v2 vocabulary size')
    return names


def normalized_joint(pixel, clip, native):
    return torch.cat([F.normalize(pixel, dim=1), ODISE_WEIGHTS[0]**.5 * F.normalize(clip, dim=1),
                      ODISE_WEIGHTS[1]**.5 * F.normalize(native, dim=1)], dim=1)


def fit_visual(files, batch):
    rng = np.random.default_rng(411)
    cov = torch.zeros((1536, 1536), device='cuda')
    samples = 0
    count_groups = 0
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            ids = z['pixel_idx']
            group = z['owner'][ids]
            keep = (group >= 0) & z['known'][ids] & ~z['uncertain'][ids]
            clip, native = z['group_clip'], z['group_native']
            if not keep.any():
                continue
            pixel = z['pixel']
            coords = z['coord']
            selection = []
            for g in np.unique(group[keep]):
                rows = np.flatnonzero(keep & (group == g))
                if len(rows) < 8 or not np.linalg.norm(clip[g]) or not np.linalg.norm(native[g]):
                    continue
                points = rng.permutation(rows)
                cells = np.floor(coords[ids[points]] / .08).astype(np.int64)
                _, first = np.unique(cells, axis=0, return_index=True)
                selection.extend(points[np.sort(first)[:16]])
                count_groups += 1
            if not selection:
                continue
            rows = np.asarray(selection)
            for subset in np.array_split(rows, max(1, (len(rows)+batch-1)//batch)):
                x = normalized_joint(*(cuda(s).float() for s in
                    (pixel[subset], clip[group[subset]], native[group[subset]])))
                cov.addmm_(x.T, x)
                samples += len(x)
    return cov / samples, samples, count_groups


def projection(cov, anchors=None):
    if anchors is None:
        _, vectors = torch.linalg.eigh(cov)
        return vectors[:, -768:].flip(1).contiguous()
    # Equal contribution by total energy for visual samples and the single category bank.
    text_cov = anchors.T @ anchors / len(anchors)
    combined = cov + text_cov * (cov.trace() / text_cov.trace())
    _, vectors = torch.linalg.eigh(combined)
    return vectors[:, -768:].flip(1).contiguous()


def banks_for(names):
    text_b = v2.encode('ViT-B/32', names)
    text_l = v2.encode(str(v2.WEIGHTS / 'ViT-L-14-336px.pt'), names)
    state = torch.load(v2.WEIGHTS/'odise-caption.pth', map_location='cpu',
                       mmap=True, weights_only=False)['model']
    text_n = text_l @ state['word_head.text_proj.weight'].numpy().T
    text_n += state['word_head.text_proj.bias'].numpy()
    return normalized_joint(*(cuda(x).float() for x in (text_b, text_l, text_n)))


def confusion(pred, idx, truth, count, domain):
    valid = truth[idx] >= 0
    use = valid if domain is None else valid & domain
    counts = count_class(pred[use], truth[idx][use], count)
    if domain is None:
        counts[0] = np.bincount(truth[truth >= 0], minlength=count)
    return counts


def local_stats(scores, feature_rows):
    # Compare a true descriptor and its alternative at both independently marked regions.
    a, b = (scores[rows, 0] - scores[rows, 1] for rows in feature_rows)
    gap = (a.mean() - b.mean()).item()
    return dict(n_a=int(len(a)), n_b=int(len(b)), gap=gap, contrast_win=float(gap > 1e-7)
                + .5*float(abs(gap) <= 1e-7), mean_a=a.mean().item(), mean_b=b.mean().item(),
                pair_fraction=float(.5*((a > 0).float().mean() + (b < 0).float().mean())))


def materialize_label(row, directory):
    with np.load(directory/f"{row['scene']}-{row['group']}-{row['frame']}.npz") as d:
        point, uv = d['point'], d['uv']
    # Annotations are rectangles in the left RGB image of a 171 px-wide preview.
    x, y = uv.T * 171 / row.get('width', 320)
    result = []
    for boxes in (row['a'], row['b']):
        ins = np.zeros(len(point), bool)
        for left, top, right, bottom in boxes:
            ins |= (x >= left) & (x < right) & (y >= top) & (y < bottom)
        result.append(np.unique(point[ins]))
    if np.intersect1d(*result).size:
        raise ValueError(f'Overlapping attribute labels: {row}')
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--objects365', type=Path, required=True)
    parser.add_argument('--train-scenes', type=int, default=48)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    classes = ('20', '200')
    with np.load(v2.FULL/'eval-text-banks.npz', allow_pickle=False) as f:
        subsets = {n:{'all':np.ones(int(n), bool)} for n in classes}
        subsets['200'].update({k:f[k] for k in ('head', 'common', 'tail')})
        names = {n:f['names'+n].tolist() for n in classes}
        queries = {n:normalized_joint(*(cuda(f[k+n]).float() for k in ('pixel','clip','native')))
                   for n in classes}
    train = sorted((v2.DATA/'cache/full/train').glob('*.npz'))
    train = [train[i] for i in np.linspace(0, len(train)-1, args.train_scenes, dtype=int)]
    labels = [] if args.labels is None else json.loads(args.labels.read_text())
    extras = list(dict.fromkeys(t for row in labels for t in row['query']))
    fit_output = out/'projection.npz'
    if args.reuse:
        with np.load(fit_output, allow_pickle=False) as f:
            visual, anchored = cuda(f['visual']), cuda(f['anchored'])
            samples, groups = int(f['samples']), int(f['groups'])
            dictionary = f['anchors'].tolist()
            train = [v2.DATA/'cache/full/train'/f'{scene}.npz' for scene in f['fit_scenes']]
        extra_banks = banks_for(extras) if extras else None
    else:
        base = objects365(args.objects365)
        source_names = {name.casefold():name for name in (*base,*names['20'],*names['200'])}
        dictionary = list(source_names.values())
        cov, samples, groups = fit_visual(train, args.batch)
        print(f'Fit samples {samples}, instances {groups}', flush=True)
        text = banks_for([f'a photo of a {name.lower()}.' for name in dictionary]+extras)
        extra_banks = text[len(dictionary):]
        visual, anchored = projection(cov), projection(cov,text[:len(dictionary)])
        np.savez(fit_output, visual=visual.cpu().numpy(), anchored=anchored.cpu().numpy(),
                 samples=samples, groups=groups, anchors=np.asarray(dictionary),
                 fit_scenes=np.asarray([p.stem for p in train]))
    paths = [(p,suffix,geometry) for suffix,geometry in v2.COHORTS
             for p in sorted((v2.ARCHIVE/f'full-view-refined-readout{suffix}'/'targets').glob('*.npz'))]
    if {p.stem for p in train} & {p.stem for p,_,_ in paths}:
        raise ValueError('Training and validation scenes overlap')
    result, attributes = {}, []
    retained = {x:np.zeros(2) for x in ('Visual768','Anchored768')}
    out_features = out/'example-targets'
    out_features.mkdir(exist_ok=True)
    modes = {'Visual768':visual, 'Anchored768':anchored}
    for path,suffix,geometry in paths:
        data = load_scene(path,suffix,geometry)
        scene_labels = [row for row in labels if row['scene']==path.stem]
        groups_pt = cuda(data['groups']).float()
        idx = data['strict']
        owner = data['owner'][idx]
        reliable = data['reliable'][idx]
        scene_counts = {n:{m:[] for m in ARMS} for n in classes}
        matching = [(row,materialize_label(row,args.labels.parent)) for row in scene_labels]
        regions = np.unique([r['group'] for r in scene_labels])
        export = np.isin(owner,regions)&reliable
        vectors = []
        attr_scores = {m:[] for m in ARMS}
        begin, batch = 0, args.batch
        while begin < len(idx):
            sl = slice(begin, begin+batch)
            try:
                region = groups_pt[cuda(owner[sl]).long().clamp_min(0)] * cuda(owner[sl]>=0)[:,None]
                x = normalized_joint(cuda(data['pixel'][sl]).float(), *region.split((768,256),dim=1))
                z = {k:x@p for k,p in modes.items()}
                if not torch.isfinite(z['Anchored768']).all().item():
                    raise ValueError(f'Nonfinite features in {path.stem}')
                def scores(q):
                    return {'LSeg':x[:,:512]@q[:,:512].T, 'ODISE':x[:,512:]@q[:,512:].T,
                            'Uncompressed':x@q.T, **{k:z[k]@(q@p).T for k,p in modes.items()}}
                predictions = {
                    n:{m:s.argmax(1).short().cpu().numpy() for m,s in scores(q).items()}
                    for n,q in queries.items()}
                local = {m:s.cpu().numpy() for m,s in scores(extra_banks).items()} if matching else {}
            except torch.cuda.OutOfMemoryError:
                if batch <= 1024:
                    raise
                batch //= 2
            else:
                for n, methods in predictions.items():
                    methods['ODISE'][owner[sl]<0] = -1
                    for m, guess in methods.items():
                        scene_counts[n][m].append(guess)
                for k, value in z.items():
                    used = cuda(reliable[sl])
                    retained[k] += (value[used].square().sum().item(),x[used].square().sum().item())
                if matching:
                    for m,s in local.items():
                        attr_scores[m].append(s)
                    vectors.append(z['Anchored768'][cuda(export[sl])].half().cpu().numpy())
                begin += batch
                continue
            torch.cuda.empty_cache()
            print(f'OOM reduced batch to {batch}',flush=True)
        result[path.stem] = {domain:{n:{m:confusion(np.concatenate(v),idx,data['truth'][n],
                          int(n),pts).tolist() for m,v in methods.items()}
                          for n,methods in scene_counts.items()}
                          for domain,pts in (('full_scene',None),('shared_mask',reliable))}
        if matching:
            by_method = {m:torch.from_numpy(np.concatenate(x)) for m,x in attr_scores.items()}
            for row,selected in matching:
                positions = [np.flatnonzero(np.isin(idx,a) & reliable & (owner==row['group']))
                             for a in selected]
                report = dict(row,n=[len(p) for p in positions])
                if min(map(len,positions)) >= 12:
                    keys = [extras.index(t) for t in row['query']]
                    report['metrics'] = {m:local_stats(data[:,keys],positions)
                                         for m,data in by_method.items()}
                attributes.append(report)
            with np.load(v2.ARCHIVE/f'full-view-mask-refine{suffix}'/path.name) as mask:
                np.savez_compressed(out_features/path.name, owner=mask['dual'], soft=mask['soft_dual'],
                                    known=mask['known'], uncertain=mask['uncertain_dual'],
                                    point_index=idx[export], fused=np.concatenate(vectors))
        print(f'{len(result)}/{len(paths)} {path.stem}', flush=True)
    total = {domain:{n:{m:v2.metrics(np.sum([a[domain][n][m] for a in result.values()],axis=0),subsets[n])
                       for m in ARMS} for n in classes} for domain in ('full_scene','shared_mask')}
    ratios = {k:float(x/y) for k,(x,y) in retained.items()}
    report = dict(train_scenes=[p.stem for p in train],validation_scenes=list(result),
                  fit_points=samples,fit_instances=groups,objects365_source_count=365,
                  anchor_unique=len(dictionary),metrics=total,counts_by_scene=result,
                  attributes=attributes,visual_energy_retained=ratios,
                  gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  basis_reused=args.reuse, eval_batch=args.batch,
                  gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                  seconds=time.monotonic()-start)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
