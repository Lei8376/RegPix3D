"""Ablate teacher weights and within-mask clustering on frozen V1 point support."""

import argparse
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as inputs
from evaluate_v2_fused_targets import gpu, load_scene
from evaluate_v2_visual_svd import banks_for, confusion, local_stats, materialize_label, normalized_joint


VOCABS = ('20', '200')
FEATURE_ARMS = ('Equal', 'Fixed3', 'Size', 'ViewSupport', 'SizeAndSupport',
                'LocalEvidence', 'KMeans', 'EMeans')
BASELINES = ('LSeg', 'ODISE', 'V1Score')
FOLLOWUP_ARMS = ('Equal', 'ViewSupport', 'ViewSupportLocal', 'ScaleSupportLocal',
                 'PlanarSupportLocal')


def normalize_region(features):
    c, n = features.split((768, 256), dim=1)
    return torch.cat((.65**.5 * F.normalize(c, dim=1), .35**.5 * F.normalize(n, dim=1)), dim=1)


def group_inputs(data, xyz, cam, soft):
    idx = data['strict']
    owner, reliable = data['owner'][idx], data['reliable'][idx]
    groups = len(data['groups'])
    group_rows = {}
    spans = np.full(groups, .9, np.float32)
    repeated = np.zeros(groups, np.float32)
    flatness = np.ones(groups, np.float32)
    core_rows = np.flatnonzero(reliable)
    core_rows = core_rows[np.argsort(owner[core_rows], kind='stable')]
    chunks = np.split(core_rows, np.flatnonzero(np.diff(owner[core_rows]))+1)
    for rows in chunks:
        if len(rows) == 0:
            continue
        group = int(owner[rows[0]])
        group_rows[group] = rows
        limits = np.quantile(xyz[idx[rows]], (.05, .95), axis=0)
        spans[group] = np.linalg.norm(limits[1]-limits[0])
        region_xyz = xyz[idx[rows]]
        if len(rows) >= 8:
            spectrum = np.linalg.eigvalsh(np.cov(region_xyz, rowvar=False))
            flatness[group] = np.sqrt(max(spectrum[0],0)/max(spectrum[-1],1e-8))
        match = cam['matched_cameras'][idx[rows]]
        visible = cam['pixel_cameras'][idx[rows]]
        overlap = np.minimum(match/visible.clip(min=1), 1)
        # A single matching camera supplies partial support.
        vote = np.minimum(match/2, 1) * (.5 + .5*overlap)
        repeated[group] = np.average(vote, weights=soft[idx[rows]].clip(min=.01))
    return group_rows, spans, repeated, flatness


def make_components(data, cam, group_rows, spans, repeated, flatness, basis, batch, followup):
    idx = data['strict']
    owner = gpu(data['owner'][idx]).long()
    raw_region = normalize_region(gpu(data['groups']).float())
    have = owner >= 0
    region = raw_region[owner.clamp_min(0)] * have[:, None]
    size_weights = 1.0 + 3.5/(1+(gpu(spans)/.85)**2)
    view_weights = .5 + 4.5*gpu(repeated)
    both_weights = (size_weights*view_weights).sqrt()
    coefficients = {
        'Fixed3': torch.full_like(owner, 3, dtype=torch.float32),
        'Size': size_weights[owner.clamp_min(0)],
        'ViewSupport': view_weights[owner.clamp_min(0)],
        'SizeAndSupport': both_weights[owner.clamp_min(0)],
    }
    if followup:
        length = gpu(spans)
        planar = ((length-.85)/.85).clamp(0,1)*((.13-gpu(flatness))/.13).clamp(0,1)
        scale = .45+(view_weights-.45)/(1+(length/1.05)**3)
        basic = {'ViewSupport': coefficients['ViewSupport']}
        local_weights = {
            'ViewSupportLocal': coefficients['ViewSupport'],
            'ScaleSupportLocal': scale[owner.clamp_min(0)],
            'PlanarSupportLocal': torch.lerp(view_weights,torch.full_like(view_weights,.45),planar)[owner.clamp_min(0)],
        }
        coefficients = basic
    else:
        local_weights = {'LocalEvidence': coefficients['SizeAndSupport']}
    local = {k:torch.empty((len(idx),basis.shape[1]),device='cuda') for k in local_weights}
    alpha_points = torch.zeros(len(idx), device='cuda')
    baseline_blocks = []
    for start in range(0, len(idx), batch):
        sl = slice(start, start+batch)
        points = idx[sl]
        l = F.normalize(gpu(data['pixel'][sl]).float(), dim=1)
        observed = normalize_region(gpu(data['odise_points'][sl]).float())
        # Only repeated observations associated with the same mask can update its prototype.
        same = (observed * region[sl]).sum(1)
        agrees = ((same-.60)/.30).clamp(0, 1)
        matched = (gpu(cam['matched_cameras'][points]).float()/2).clamp(0, 1)
        alpha = .35*agrees*matched*gpu(data['reliable'][points])
        local_region = region[sl] + alpha[:, None]*(observed-region[sl])
        lproj = l @ basis[:512]
        oproj = region[sl] @ basis[512:]
        local_region_proj = local_region @ basis[512:]
        for k, gains in local_weights.items():
            local[k][sl] = lproj + gains[sl, None]*local_region_proj
        alpha_points[sl] = alpha
        baseline_blocks.append((oproj.half(),lproj.half()))
    oproj, lproj = (torch.cat(x) for x in zip(*baseline_blocks))
    eligible = np.concatenate(list(group_rows.values()))
    info = {name: {'mean': float(value[have].mean()), 'min': float(value[have].min()),
                   'max': float(value[have].max())} for name, value in coefficients.items()}
    info.update(local_points=int((alpha_points>0).sum()), reliable_points=len(eligible),
                median_mask_extent=float(np.median([spans[g] for g in group_rows])),
                mean_mask_support=float(np.mean([repeated[g] for g in group_rows])))
    return dict(region=region.half(), lproj=lproj, oproj=oproj, local=local, weights=coefficients, info=info)


def distance(x, centers):
    return centers.square().sum(1)[None] - 2*x@centers.T


def lloyd(x, initial, steps=8):
    centers = initial.clone()
    for _ in range(steps):
        labels = distance(x, centers).argmin(dim=1)
        count = torch.bincount(labels, minlength=len(centers))
        values = torch.zeros_like(centers).index_add_(0, labels, x)
        centers = torch.where(count[:, None]>0, values/count.clamp_min(1)[:, None], centers)
    return centers


def cluster_prototypes(local, group_rows, emean, seed):
    names = ('KMeans', 'EMeans')
    rng = np.random.default_rng(seed)
    output = {name: local.half().clone() for name in names}
    timings = dict.fromkeys(names, 0.)
    distortion = dict.fromkeys(names, 0.)
    points, groups = 0, 0
    for rows in group_rows.values():
        if len(rows)<48:
            continue
        features = local[gpu(rows)]
        # Center each mask so the clustering distance reflects within-instance variation.
        offset = features.mean(dim=0, keepdim=True)
        x = features - offset
        take = rng.choice(len(rows), min(384, len(rows)), replace=False)
        train = x[gpu(take)].contiguous()
        first = train[:1]
        second = train[(train-first).square().sum(1).argmax()][None]
        third = train[torch.minimum((train-first).square().sum(1),
                                    (train-second).square().sum(1)).argmax()][None]
        init = torch.cat((first, second, third))
        if (third-first).square().sum()<1e-8:
            continue
        for name in names:
            torch.cuda.synchronize()
            start = time.monotonic()
            if name == 'KMeans':
                centers = lloyd(train, init)
            else:
                engine = emean(train.shape[1], 3, nepochs=3, batch_size=min(128, len(train)//2),
                               seed=1234, assignment_backend='native', capture_assignments=False,
                               unused_threshold=0)
                centers, _ = engine.train(train, init_centroids=init.clone())
            torch.cuda.synchronize()
            timings[name] += time.monotonic()-start
            labels = distance(x, centers).argmin(1)
            fit = centers[labels]
            distortion[name] += (x-fit).square().sum().item()
            # Keep each point and its mask. Average the feature slightly toward its prototype.
            output[name][gpu(rows)] = (offset + .75*x + .25*fit).half()
        points += len(rows)
        groups += 1
    return output, {'seconds':timings,'total_sse':distortion,'points':points,'groups':groups}


def scores(lseg, region, features, query, compressed, vocab):
    l = lseg @ query[:, :512].T
    # Undo the square roots for standardization in the prior score readout.
    c = region[:, :768] @ query[:, 512:1280].T
    n = region[:, 768:] @ query[:, 1280:].T
    unit_scores = lambda matrix: (matrix-matrix.mean(1,keepdim=True))/matrix.std(1,keepdim=True,correction=0).clamp_min(.01)
    weight = float(np.clip((int(vocab)/40.)**1.55,.30,4.))
    return {'LSeg':l, 'ODISE':c+n,
            'V1Score':unit_scores(l) + weight*(.65*unit_scores(c/.65)+.35*unit_scores(n/.35)),
            **{k:value @ compressed.T for k,value in features.items()}}


def scene_predictions(data, comp, cluster, queries, basis, extras, labels, batch, arms):
    predictions = {n:{m:[] for m in arms} for n in VOCABS}
    detail = defaultdict(list)
    prepared = {n:q@basis for n,q in queries.items()}
    if labels:
        local_query = extras @ basis
    idx = data['strict']
    for begin in range(0,len(idx),batch):
        sl = slice(begin,begin+batch)
        l = F.normalize(gpu(data['pixel'][sl]).float(),dim=1)
        region = comp['region'][sl].float()
        zp, zo = comp['lproj'][sl].float(), comp['oproj'][sl].float()
        variants = {
            'Equal':zp+zo, **{m:zp+w[sl,None]*zo for m,w in comp['weights'].items()},
            **{k:v[sl] for k,v in comp['local'].items()},
            **{k:v[sl].float() for k,v in cluster.items()},
        }
        for n,q in queries.items():
            for method, score in scores(l,region,variants,q,prepared[n],n).items():
                choice = score.argmax(1).short().cpu().numpy()
                if method == 'ODISE':
                    choice[data['owner'][idx[sl]]<0] = -1
                predictions[n][method].append(choice)
        if labels:
            for method, value in scores(l,region,variants,extras,local_query,'200').items():
                detail[method].append(value.float().cpu())
    return ({n:{m:np.concatenate(x) for m,x in ds.items()} for n,ds in predictions.items()},
            {m:torch.cat(x) for m,x in detail.items()})


def attribute_scores(data, probes, extras, scores_by_method):
    idx, full_owner, reliable = (data[k] for k in ('strict','owner','reliable'))
    result = []
    for row, known in probes:
        loc = [np.flatnonzero(np.isin(idx, p)&reliable[idx]&(full_owner[idx]==row['group']))
               for p in known]
        if min(map(len,loc))<12:
            continue
        keys = [extras.index(q) for q in row['query']]
        result.append(dict(row, n=list(map(len,loc)),
                           metrics={k:local_stats(x[:,keys],loc) for k,x in scores_by_method.items()
                                    if k!='V1Score'}))
    return result


def summarize_counts(per_scene, subsets, arms):
    first = next(iter(per_scene.values()))
    return {domain:{n:{arm:inputs.metrics(np.sum([s[domain][n][arm] for s in per_scene.values()],axis=0),
                                          subsets[n])
                      for arm in arms} for n in VOCABS} for domain in first}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--subset', type=int)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--followup', action='store_true', help='Test cross-view fusion with a large-surface prior')
    args = parser.parse_args()
    arms = (*BASELINES, *(FOLLOWUP_ARMS if args.followup else FEATURE_ARMS))
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    warnings.filterwarnings('ignore', message='An output with one or more elements was resized')
    # Upstream native PyTorch modules copied unmodified into the experiment directory.
    if not args.followup:
        sys.path.insert(0, str(args.out))
        emean = import_module('reference.e_means_torch').Emeans
    with np.load(args.pilot/'projection.npz') as f:
        basis = gpu(f['visual'])
    with np.load(inputs.FULL/'eval-text-banks.npz') as f:
        subsets = {n:{'all':np.ones(int(n),bool)} for n in VOCABS}
        subsets['200'].update({n:f[n] for n in ('head','common','tail')})
        text = {n: normalized_joint(*(gpu(f[k+n]).float() for k in ('pixel','clip','native'))) for n in VOCABS}
    label_path = args.pilot/'inspection/attributes.json'
    probes = json.loads(label_path.read_text())
    extras = list(dict.fromkeys(q for row in probes for q in row['query']))
    encoded = banks_for(extras)
    paths = [(p,suffix,geometry) for suffix,geometry in inputs.COHORTS
             for p in sorted((inputs.ARCHIVE/f'full-view-refined-readout{suffix}'/'targets').glob('*.npz'))]
    per_scene, attributes, diagnostics = {}, [], {}
    for i,(path,suffix,geometry) in enumerate(paths[:args.subset],1):
        data = load_scene(path,suffix,geometry)
        with (np.load(path, allow_pickle=False) as z,
              np.load(inputs.ARCHIVE/'inputs'/geometry/f'{path.stem}_geometry.npz') as geo,
              np.load(inputs.ARCHIVE/f'full-view-mask-refine{suffix}'/path.name) as shape):
            cam = {k:z[k] for k in ('matched_cameras','pixel_cameras')}
            xyz, soft = geo['xyz'], shape['soft_dual']
        group_rows, spans, repeated, flatness = group_inputs(data,xyz,cam,soft)
        selected = [(r,materialize_label(r,label_path.parent)) for r in probes if r['scene']==path.stem]
        current = args.batch
        while True:
            try:
                comp = make_components(data,cam,group_rows,spans,repeated,flatness,basis,current,args.followup)
                if args.followup:
                    cluster, costs = {}, {}
                else:
                    cluster, costs = cluster_prototypes(comp['local']['LocalEvidence'],group_rows,emean,801+i)
                pred, detail = scene_predictions(data,comp,cluster,text,basis,encoded,selected,current,arms)
            except torch.cuda.OutOfMemoryError:
                comp = cluster = pred = detail = None
                if current <= 512:
                    raise
                current //= 2
            else:
                break
            torch.cuda.empty_cache()
            print(f'{path.stem} reduced point batch to {current}', flush=True)
        idx = data['strict']
        per_scene[path.stem] = {
            domain:{n:{m:confusion(g,idx,data['truth'][n],int(n),support).tolist() for m,g in p.items()}
                    for n,p in pred.items()}
            for domain,support in (('full_scene',None),('shared_mask',data['reliable'][idx]))
        }
        if selected:
            attributes.extend(attribute_scores(data,selected,extras,detail))
        diagnostics[path.stem] = dict(comp['info'], clustering=costs)
        print(f'{i}/{args.subset or len(paths)} {path.stem}, clustered masks {costs.get("groups", 0)}',
              flush=True)
        del comp, cluster, pred, detail
    groups = {k:[a for a in attributes if a['kind']==k] for k in ('part','color','material','texture')}
    attr = {k: {m:{'n':len(g),'ranking':sum(a['metrics'][m]['contrast_win'] for a in g),
                    'balanced_point_accuracy':float(np.mean([a['metrics'][m]['pair_fraction'] for a in g]))}
                 for m in arms if m!='V1Score'} for k,g in groups.items() if g}
    report = {
        'scenes':list(per_scene),'metrics':summarize_counts(per_scene,subsets,arms),
        'attributes':attr,'attribute_cases':attributes,'counts_by_scene':per_scene,
        'diagnostics':diagnostics,'seconds':time.monotonic()-start,
        'gpu':torch.cuda.get_device_name(),'torch_version':torch.__version__,
        'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20,
        'projection':'Frozen pure visual SVD 768 from the previous pilot for all fused feature arms',
        'generation_uses_text':False,'scoring_reference':'V1Score uses prior per-vocabulary readout gains and standardization',
    }
    filename = 'followup.json' if args.followup else 'summary.json'
    (args.out/filename).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
