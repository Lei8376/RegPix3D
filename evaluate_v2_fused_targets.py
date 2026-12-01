"""Compare frozen V1 dual-space readout with one-vector V2 targets on ScanNet."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as v2


METRICS = v2.FULL / 'teacher-metrics'
SPACE = METRICS / 'v2-space-comparison-score-alignment'
ORTHOGONAL = METRICS / 'v2-alignment-adapter-audit'
VOCABS = ('20', '200')
DOMAINS = ('full_scene', 'shared_reliable_mask')


def gpu(value):
    return torch.as_tensor(value, device='cuda')


def score_whiten(value, cov):
    return value / ((value @ cov * value).sum(1).clamp_min(.0001).sqrt()[:, None])


def standardize(value):
    return (value-value.mean(1,keepdim=True))/value.std(1,correction=0,keepdim=True).clamp_min(.01)


def load_scene(path, suffix, geometry):
    with (np.load(path, allow_pickle=False) as z,
          np.load(v2.ARCHIVE/f'full-view-mask-refine{suffix}'/path.name, allow_pickle=False) as shape,
          np.load(v2.ARCHIVE/'inputs'/geometry/f'{path.stem}_geometry.npz', allow_pickle=False) as geo,
          np.load(v2.DATA/'cache/full/val'/path.name, allow_pickle=False) as val):
        xyz = geo['xyz']
        if any(not np.array_equal(xyz,val[k]) for k in ('coord','coord200') if k in val):
            raise ValueError(f'{path.stem}: vertex order mismatch')
        owner, soft, known, uncertain = (shape[k] for k in ('dual','soft_dual','known','uncertain_dual'))
        strict = np.flatnonzero(z['strict'])
        pixel, groups = z['pixel200'], z['centroids']
        core, good = v2.core_means(pixel, strict, owner, soft, known, uncertain, len(groups))
        good &= (np.linalg.norm(core,axis=1) > .9) & (np.linalg.norm(groups[:,:768],axis=1) > 1e-6)
        reliable = known & ~uncertain & (owner >= 0) & good[owner.clip(min=0)]
        if not reliable[strict].sum() == reliable.sum():
            raise ValueError(f'{path.stem}: reliable mask lacks strict projection')
        return dict(strict=strict, pixel=pixel, groups=groups, core=core, reliable=reliable,
                    owner=owner, have_odise=z['has_point_odise'], odise_points=z['odise_points'],
                    truth={n:val['truth'+n] for n in VOCABS})


@torch.inference_mode()
def predictions(data, banks, adapters, q):
    groups = gpu(data['groups']).float()
    cores = gpu(data['core']).float()
    regional_clip = F.normalize(groups[:,:768],dim=1)
    regional_native = F.normalize(groups[:,768:],dim=1)
    cov_b, cov_l, cov_n = (adapters['score_variance_'+k] for k in ('lseg','clip','native'))
    core_orth = cores @ q
    core_ortho = score_whiten(core_orth,cov_l)
    core_query = score_whiten(cores,cov_b) @ adapters['score_l14_768_lseg']
    core_b = score_whiten(cores,cov_b)
    projection = adapters['score_l14_512_axes']
    split_scores = {n:{} for n in VOCABS}

    for start in range(0,len(data['strict']),8192):
        sl = slice(start,start+8192)
        idx = data['strict'][sl]
        x = F.normalize(gpu(data['pixel'][sl]).float(),dim=1)
        owner = gpu(data['owner'][idx]).long()
        safe_owner = owner.clamp_min(0)
        member = owner >= 0
        reliable = gpu(data['reliable'][idx])
        has_direct = gpu(data['have_odise'][idx])
        use_region = member | has_direct

        # The V1 readout mixes projected region observations and the associated 3D prototype.
        direct = gpu(data['odise_points'][sl]).float()
        coef = .65*has_direct[member,None].float()
        direct[member] = coef*direct[member] + (1-coef)*groups[safe_owner[member]]
        c_direct = F.normalize(direct[:,:768],dim=1)
        n_direct = F.normalize(direct[:,768:],dim=1)

        # V2 uses one region target on reliable mask points and a projected LSeg fallback.
        c = regional_clip[safe_owner]
        native = regional_native[safe_owner]
        c_scaled, n_scaled = score_whiten(c,cov_l), score_whiten(native,cov_n)
        region_l = (.65*c_scaled + .35*(n_scaled @ adapters['score_l14_768_native'])) * reliable[:,None]
        region_b = (.65*(c_scaled @ adapters['score_b32_512_clip']) +
                    .35*(n_scaled @ adapters['score_b32_512_native'])) * reliable[:,None]
        x_b = score_whiten(x,cov_b)
        x_mapped = x @ q
        x_orth = score_whiten(x_mapped,cov_l)
        x_query = x_b @ adapters['score_l14_768_lseg']
        local_ortho = torch.where(reliable[:,None],core_ortho[safe_owner],x_orth)
        local_query = torch.where(reliable[:,None],core_query[safe_owner],x_query)
        regional_b = torch.where(reliable[:,None],core_b[safe_owner],x_b)
        ortho = local_ortho + 3*region_l
        dense = x_orth + 3*region_l
        residual = .5*(local_ortho+x_orth) + 3*region_l
        query = local_query + 3*region_l
        b32 = regional_b + 3*region_b
        direct_l = (.65*score_whiten(c_direct,cov_l) +
                    .35*(score_whiten(n_direct,cov_n) @ adapters['score_l14_768_native'])) * use_region[:,None]
        direct_targets = {f'v2_l14_orthogonal_paired_768_{gain}': x_orth + gain*direct_l
                          for gain in (1,2,3,4)}
        direct_query_target = x_query + 3*direct_l
        direct_compact_target = (x_orth + 3*direct_l) @ projection

        for n,(text_b,text_l,text_n) in banks.items():
            pixel = x @ text_b.T
            gain = float(np.clip((len(text_b)/40.)**1.55,.30,4.))
            v1_region = use_region[:,None]*(
                .65*standardize(c_direct @ text_l.T) + .35*standardize(n_direct @ text_n.T))
            pixel_scores = standardize(pixel)
            compressed = text_l @ projection
            methods = {
                'v1_dual_space_frozen_readout': pixel_scores + gain*v1_region,
                'v1_dual_space_paired_fixed3': pixel_scores + 3*v1_region,
                'lseg_native_512': pixel,
                'v2_b32_query_fit_512': b32 @ text_b.T,
                'v2_l14_query_fit_768': query @ text_l.T,
                'v2_l14_orthogonal_region_768': ortho @ text_l.T,
                'v2_l14_orthogonal_region_512': (ortho @ projection) @ compressed.T,
                'v2_l14_orthogonal_dense_768': dense @ text_l.T,
                'v2_l14_orthogonal_dense_512': (dense @ projection) @ compressed.T,
                'v2_l14_orthogonal_residual_768': residual @ text_l.T,
                'v2_l14_orthogonal_residual_512': (residual @ projection) @ compressed.T,
                'v2_l14_query_fit_paired_768_3': direct_query_target @ text_l.T,
                'v2_l14_orthogonal_paired_512_3': direct_compact_target @ compressed.T,
            }
            methods.update({key:target @ text_l.T for key,target in direct_targets.items()})
            for method,score in methods.items():
                split_scores[n].setdefault(method,[]).append(score.argmax(1).short().cpu().numpy())
    return {n:{m:np.concatenate(rows) for m,rows in arms.items()} for n,arms in split_scores.items()}


def count_class(pred, truth, classes):
    visible = pred >= 0
    return np.stack([np.bincount(x,minlength=classes) for x in (truth,pred[visible],truth[pred==truth])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with np.load(v2.FULL/'eval-text-banks.npz',allow_pickle=False) as z:
        names = z['names20'].tolist()+z['names200'].tolist()
        subsets = {'20':{'all':np.ones(20,bool)},
                   '200':{'all':np.ones(200,bool), **{k:z[k] for k in ('head','common','tail')}}}
    queries,_,_ = v2.build_banks(names,[])
    banks = {n:tuple(gpu(x[s]) for x in queries)
             for n,s in (('20',slice(0,20)),('200',slice(20,None)))}
    required = ('score_variance_lseg','score_variance_clip','score_variance_native',
                'score_l14_512_axes','score_l14_768_lseg','score_l14_768_native',
                'score_b32_512_native','score_b32_512_clip')
    with np.load(SPACE/'adapters.npz',allow_pickle=False) as z:
        adapters = {k:gpu(z[k]) for k in required}
    with np.load(ORTHOGONAL/'orthogonal_adapters.npz',allow_pickle=False) as z:
        q = gpu(z['text_orthogonal_lseg_to_l14'])
    total = {d:{n:{} for n in VOCABS} for d in DOMAINS}
    all_scenes = []
    for suffix,geometry in v2.COHORTS:
        for path in sorted((v2.ARCHIVE/f'full-view-refined-readout{suffix}'/'targets').glob('*.npz')):
            data = load_scene(path,suffix,geometry)
            pred = predictions(data,banks,adapters,q)
            for n,methods in pred.items():
                truth = data['truth'][n]
                visible_truth = truth[data['strict']]
                full_gt = truth[truth>=0]
                reliable = data['reliable'][data['strict']] & (visible_truth >= 0)
                for method,labels in methods.items():
                    observed = visible_truth >= 0
                    full = count_class(labels[observed],visible_truth[observed],int(n))
                    full[0] = np.bincount(full_gt,minlength=int(n))
                    shared = count_class(labels[reliable],visible_truth[reliable],int(n))
                    for d,row in zip(DOMAINS,(full,shared)):
                        total[d][n][method] = total[d][n].get(method,0)+row
            all_scenes.append(path.stem)
            if len(all_scenes)%5==0:
                print(f'{len(all_scenes)}/25',flush=True)
    prior = json.loads((SPACE/'summary.json').read_text())
    if set(all_scenes) != set(prior['val_scenes']):
        raise ValueError('Validation scenes changed')
    results = {d:{n:{m:v2.metrics(row,subsets[n]) for m,row in methods.items()}
                  for n,methods in vocabs.items()} for d,vocabs in total.items()}
    # Compare paired denominators with the original region adapter audit.
    for n in VOCABS:
        expected = prior['counts'][n]['score_l14_768_fixed_odise3'][0]
        for counts in total['shared_reliable_mask'][n].values():
            if not np.array_equal(counts[0],expected):
                raise ValueError(f'Shared reliable points changed for ScanNet{n}')
    args.out.mkdir(parents=True,exist_ok=False)
    report = dict(scenes=all_scenes, domain=dict(full_scene='all labelled vertices; no depth observation is a miss',
                  shared_reliable_mask='reliable V1 mask points with both teacher references'),
                  common_support='all arms use strict RGB-depth projections for both vocabularies',
                  fusion_weight='V2 applies the same fixed ODISE:LSeg ratio to both vocabularies; the default is 3:1',
                  seconds=time.monotonic()-start,metrics=results,
                  counts={d:{n:{m:row.tolist() for m,row in methods.items()}
                             for n,methods in vocab.items()} for d,vocab in total.items()})
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for d,vocabs in results.items():
        print(d)
        for arm,fine in vocabs['200'].items():
            print(arm,*[f'{m["mIoU"]:.3f}/{m["mAcc"]:.3f}'
                        for m in (vocabs['20'][arm]['all'],fine['all'],fine['head'],fine['common'],fine['tail'])])


if __name__ == '__main__':
    main()
