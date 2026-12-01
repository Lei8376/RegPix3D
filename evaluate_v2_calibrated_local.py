"""Check local evidence on the previously calibrated single-vector readout."""

import argparse
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import time
import sys
import warnings

import numpy as np
import torch
from torch.nn import functional as F

import compare_v2_semantic_spaces as source
from evaluate_v2_fused_targets import gpu, load_scene, score_whiten, standardize
from evaluate_v2_fusion_policy import (
    attribute_scores, cluster_prototypes, group_inputs, normalize_region, summarize_counts,
)
from evaluate_v2_visual_svd import banks_for, confusion, materialize_label
from f3d_view_evidence import view_split

ARM_FEATURES = ('Region', 'FixedLocal', 'GatedLocal')
RESIDUAL_ARMS = ('FixedLocal', 'Residual075', 'Residual150', 'ResidualViews')
SIZE_ARMS = ('Residual075', 'MeanBoost', 'SizeBoost', 'SizeSupportBoost')
CHOICE_ARMS = ('Residual075', 'MeanReliability', 'SoftMin', 'KMeansLSeg', 'EMeansLSeg')
VIEW_ARMS = ('Residual075', 'MatchedMean', 'RepeatWeight', 'RepeatResidual')
NEIGHBOR_ARMS = ('Residual075', 'MeanNeighborGain', 'NeighborGain', 'NeighborSigned')
TEXT_ARMS = ('Residual075', 'Objects365ScanNet')
VOCABS = ('20', '200')


def one_batch(region, observed, member, seen, matched, cameras, bases, covariance, x,
              local_core=None, pixel_views=None, odise_gains=None, local_mixes=None, repeat_evidence=None,
              keep_local100=False):
    row = torch.where(member[:,None], region, observed)
    have = member | seen
    same = (normalize_region(observed)*normalize_region(region)).sum(1)
    agreement = ((same-.60)/.30).clamp(0,1)
    gate = agreement*(matched.float()/2).clamp(0,1)*member*seen
    fine = 2.5+2.5*(cameras.float()/4).clamp(0,1)
    pixel = [(score_whiten(x,cov[0]) @ w[0]) for w,cov in zip(bases,covariance)]
    coeff = {'Region': torch.zeros_like(gate), 'FixedLocal':.65*(member & seen), 'GatedLocal':.65*gate}
    if local_core is not None:
        coeff = {'FixedLocal': coeff['FixedLocal']}
    if local_mixes is not None:
        coeff.update(local_mixes)
    result = {}
    fixed_odise = None
    for name,alpha in coeff.items():
        value = torch.lerp(row, observed, alpha[:,None].float())
        c,n = (F.normalize(a,dim=1) for a in value.split((768,256),dim=1))
        if name=='FixedLocal':
            fixed_odise = (c,n)
        regional = [(.65*(score_whiten(c,cov[1])@w[1]) + .35*(score_whiten(n,cov[2])@w[2]))
                    *have[:,None] for w,cov in zip(bases,covariance)]
        if odise_gains is not None:
            region_term = .45*regional[0]+fine[:,None]*regional[1]
        result[name] = pixel[0]+pixel[1]+.45*regional[0]+fine[:,None]*regional[1]
    if local_core is not None:
        core, use_core = local_core
        core_projected = sum(score_whiten(core, cov[0]) @ w[0]
                             for w, cov in zip(bases, covariance))
        # Retain the calibrated region term and reweight the mask-centered LSeg detail.
        residual = (pixel[0]+pixel[1]-core_projected)*use_core[:, None]
        baseline = result['FixedLocal']
        base075 = baseline-.25*residual
        if repeat_evidence is not None:
            local_weight, control, repeat_scores, repeat = repeat_evidence
            result = dict(
                Residual075=base075,
                MatchedMean=base075+control[:,None]*residual,
                RepeatWeight=base075+local_weight[:,None]*residual,
                RepeatResidual=base075+.35*repeat_scores[:,None]*(repeat.float()-residual),
            )
        elif local_mixes is not None:
            result = {'Residual075':base075,
                      **{name:result[name]-.25*residual for name in local_mixes}}
        elif odise_gains is None:
            result.update(Residual075=base075, Residual150=baseline+.50*residual,
                          ResidualViews=baseline+(.50*pixel_views.float().clamp(0,3)-1)[:, None]*residual)
        else:
            boosted = {name:gain[:,None]*region_term for name,gain in odise_gains.items()}
            result = {'Residual075':base075, **{name:base075+delta for name,delta in boosted.items()}}
            if keep_local100:
                result['FixedLocal']=baseline
                result.update({name+'Local100':baseline+delta for name,delta in boosted.items()})
    return result, fixed_odise, have


def odise_size_gains(data, path, suffix, geometry, cam, frequency):
    idx = data['strict']
    at = data['owner'][idx].clip(min=0)
    active = data['reliable'][idx]
    with (np.load(source.ARCHIVE/'inputs'/geometry/f'{path.stem}_geometry.npz') as geo,
          np.load(source.ARCHIVE/f'full-view-mask-refine{suffix}'/path.name) as shape):
        groups, extent, support, _ = group_inputs(data,geo['xyz'],cam,shape['soft_dual'])
    strength = .45/(1+(extent[at]/.75)**2)
    strength *= active
    mean = strength.sum()/max(1, int(active.sum()))
    supported = strength*(.50+.50*support[at])
    if supported.sum() > 0:
        supported *= strength.sum()/supported.sum()
    gains = {'MeanBoost':(mean*active).astype(np.float32), 'SizeBoost':strength,
             'SizeSupportBoost':supported}
    # GT enters the report after all gains are fixed.
    truth = data['truth']['200'][idx]
    audit = {}
    for name, accepted in frequency.items():
        valid = active & (truth >= 0) & accepted[truth.clip(min=0)]
        audit[name] = dict(small_points=int((valid & (extent[at] < .75)).sum()),
                           points=int(valid.sum()))
    info = dict(eligible_points=int(active.sum()), masks=len(groups),
                median_extent=float(np.median([extent[g] for g in groups])) if groups else None,
                mean_added_weight=float(mean),
                ranges={name:[float(g[active].min()),float(g[active].max())]
                        for name,g in gains.items()} if active.any() else {},
                size_by_category_frequency=audit)
    return gains, info


def neighbor_gains(data,path=None,geometry=None,*,xyz=None):
    from scipy.stats import rankdata

    ids = data['strict']
    valid = data['reliable'][ids]
    owner = data['owner'][ids]
    groups, count = np.unique(owner[valid],return_counts=True)
    groups = groups[count>=16]
    empty = np.zeros(len(ids),np.float32)
    if len(groups)<3:
        return {name:empty for name in NEIGHBOR_ARMS[1:]}, {'masks':0,'points':0,'mean_gain':0.}
    if xyz is None:
        with np.load(source.ARCHIVE/'inputs'/geometry/f'{path.stem}_geometry.npz') as geo:
            xyz=geo['xyz']
    centers = np.zeros((len(data['groups']),3),np.float32)
    np.add.at(centers,owner[valid],xyz[ids[valid]])
    n=np.bincount(owner[valid],minlength=len(centers)).clip(min=1)
    center=gpu(centers[groups]/n[groups,None]).float()
    distance=torch.cdist(center,center)
    distance.fill_diagonal_(torch.inf)
    nearest=distance.topk(min(5,len(groups)-1),largest=False).indices
    ls=F.normalize(gpu(data['core'][groups]).float(),dim=1)
    od=normalize_region(gpu(data['groups'][groups]).float())
    # Estimate the separation from nearby masks independently in each teacher's native space.
    lmargin = (1-(ls[:,None]*ls[nearest]).sum(-1).max(1).values).cpu().numpy()
    omargin = (1-(od[:,None]*od[nearest]).sum(-1).max(1).values).cpu().numpy()
    advantage=(rankdata(omargin)-rankdata(lmargin))/max(1,len(groups)-1)
    signed=np.zeros(len(centers),np.float32)
    signed[groups]=.45*advantage
    signed=signed[owner.clip(min=0)]*valid
    positive=signed.clip(min=0)
    eligible=valid & np.isin(owner,groups)
    mean = float(positive[eligible].mean())
    signed[eligible] -= signed[eligible].mean()
    return {'MeanNeighborGain':(mean*eligible).astype(np.float32),
            'NeighborGain':positive,'NeighborSigned':signed}, {
                'masks':len(groups),'points':int(eligible.sum()),'mean_gain':mean}


def local_semantic_choices(data, cam, emean, batch):
    idx = data['strict']
    owners = data['owner'][idx]
    good = data['reliable'][idx]
    selected = np.flatnonzero(good)
    ordered = selected[np.argsort(owners[selected], kind='stable')]
    groups = {owners[rows[0]]:rows for rows in np.split(
        ordered, np.flatnonzero(np.diff(owners[ordered]))+1) if len(rows)}
    point = F.normalize(gpu(data['pixel']).float(), dim=1)
    clustered, stats = cluster_prototypes(point, groups, emean, seed=411)
    del point
    observed = data['have_odise'][idx]
    eligible = good & observed
    bank = normalize_region(gpu(data['groups']).float())
    agreement = np.zeros(len(idx), np.float32)
    for start in range(0, len(idx), batch):
        sl = slice(start,start+batch)
        direct = normalize_region(gpu(data['odise_points'][sl]).float())
        region = bank[gpu(owners[sl].clip(min=0)).long()]
        agreement[sl] = ((direct*region).sum(1).sub(.60).div(.30)).clamp(0,1).cpu().numpy()
    matched = cam['matched_cameras'][idx]
    visible = cam['pixel_cameras'][idx]
    support = np.minimum(matched/2,1)*(.5+.5*np.minimum(matched/visible.clip(min=1),1))
    avg = (agreement+support)/2
    tau = .15
    lower = avg - tau*np.log(np.cosh((agreement-support)/(2*tau)))
    avg_weight, soft_weight = (.5+.5*avg), (.5+.5*lower)
    if eligible.any():
        # Match the total local ODISE contribution for the two reliability aggregators.
        soft_weight *= avg_weight[eligible].mean()/soft_weight[eligible].mean()
    default = .65*((owners>=0)&observed)
    mixes = {k:np.where(eligible,.65*v,default).astype(np.float32)
             for k,v in (('MeanReliability',avg_weight),('SoftMin',soft_weight))}
    stats.update(mix_points=int(eligible.sum()),
                 mean_local_odise={k:float(v[eligible].mean()) for k,v in mixes.items()} if eligible.any() else {})
    return mixes, clustered, stats


def nudge_lseg(vector, x, clustered, bases, covariance):
    result = {}
    original = x.half()
    projected = sum(score_whiten(x,cov[0]) @ w[0] for w,cov in zip(bases,covariance))
    for name, value in clustered.items():
        changed = (value != original).any(1)
        new = F.normalize(value.float(), dim=1)
        adjusted = sum(score_whiten(new,cov[0]) @ w[0] for w,cov in zip(bases,covariance))
        result[name+'LSeg'] = vector+.75*(adjusted-projected)*changed[:,None]
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--batch',type=int,default=8192)
    tests = p.add_mutually_exclusive_group()
    tests.add_argument('--object-anchors', action='store_true',
                       help='Swap generic ImageNet anchors for Objects365 in the calibrated F3D')
    tests.add_argument('--neighbor-confidence', action='store_true',
                       help='Compare visual separation of neighboring masks')
    tests.add_argument('--view-repeat', action='store_true',
                       help='Compare visual details across disjoint cached camera sets')
    tests.add_argument('--local-choice', action='store_true',
                       help='Compare soft-min and within-mask teacher prototypes')
    tests.add_argument('--size-gate', action='store_true',
                       help='Compare continuous ODISE size and view-support reweighting')
    tests.add_argument('--residual', action='store_true',
                   help='Compare LSeg local detail weights on frozen V1 masks')
    args=p.parse_args()
    feature_arms = ARM_FEATURES
    if args.residual:
        feature_arms = RESIDUAL_ARMS
    if args.size_gate:
        feature_arms = SIZE_ARMS
    if args.local_choice:
        feature_arms = CHOICE_ARMS
        sys.path.insert(0,str(args.out))
        emean = import_module('reference.e_means_torch').Emeans
        warnings.filterwarnings('ignore', message='An output with one or more elements was resized')
    if args.view_repeat:
        feature_arms = VIEW_ARMS
    if args.neighbor_confidence:
        feature_arms = NEIGHBOR_ARMS
    if args.object_anchors:
        feature_arms = TEXT_ARMS
    arms = ('LSeg', 'ODISE', *feature_arms)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with np.load(source.FULL/'eval-text-banks.npz') as f:
        subsets={n:{'all':np.ones(int(n),bool)} for n in VOCABS}
        subsets['200'].update({k:f[k] for k in ('head','common','tail')})
        class_names = f['names20'].tolist()+f['names200'].tolist()
    with np.load(source.FULL/'teacher-metrics/v2-joint-adapter-paired/projection.npz') as f:
        basis=gpu(f['basis'])
        bases=[chunk.split((512,768,256),dim=0) for chunk in basis.split(1536,dim=0)]
        covariance=[tuple(gpu(f[f'cov_{i}_{j}']) for j in range(3)) for i in range(2)]
        q = gpu(f['query'])
        queries={'20':q[:20], '200':q[20:]}
        # The frozen basis preserves the centered ScanNet query rows in each source space.
        wide = q @ basis.T
        native_queries={
            '20':wide[:20,:1536].split((512,768,256),dim=1),
            '200':wide[20:,1536:].split((512,768,256),dim=1),
        }
    labelpath=args.pilot/'inspection/attributes.json'
    probes=json.loads(labelpath.read_text())
    extras=list(dict.fromkeys(q for row in probes for q in row['query']))
    text=banks_for(extras)
    features=text.split((512,768,256),dim=1)
    attr_query=torch.cat((features[0],features[1]/.65**.5,features[2]/.35**.5),dim=1) @ basis[1536:]
    anchor_info = {}
    if args.object_anchors:
        from evaluate_v2_joint_adapter import joint_basis
        objects = (args.pilot/'objects365-v2-classes.txt').read_text().splitlines()
        assert len(objects)==365
        extra_names = list(dict.fromkeys(objects+class_names))
        native, anchors, _ = source.build_banks(class_names,extra_names)
        query, alternative, rank, alt_cov = joint_basis(native,anchors)
        if not torch.allclose(wide,gpu(query),atol=1e-5,rtol=1e-5):
            raise ValueError('The ScanNet queries changed')
        alternative = gpu(alternative)
        alt_bases = [a.split((512,768,256),dim=0) for a in alternative.split(1536,dim=0)]
        alt_queries = dict(zip(VOCABS,(gpu(query[:20])@alternative,gpu(query[20:])@alternative)))
        alt_attributes = torch.cat((features[0],features[1]/.65**.5,features[2]/.35**.5),dim=1) @ alternative[1536:]
        anchor_info = dict(source='Objects365 v2 class names plus ScanNet20/200',
                           anchors=len(extra_names), rank=rank, fusion='Residual075',
                           fixed_source_calibration=all(
                               np.allclose(x,y.cpu().numpy(),atol=1e-5)
                               for a,b in zip(alt_cov,covariance) for x,y in zip(a,b)))
        if not anchor_info['fixed_source_calibration']:
            raise ValueError('The source calibration changed')
    counts, attributes, diagnostics={}, [], {}
    for suffix,geometry in source.COHORTS:
        if args.view_repeat:
            batch_name = Path(geometry.removesuffix('-grow'))
            manifest = json.loads(Path(f'{batch_name}-projection/summary.json').read_text())['scenes']
        paths=sorted((source.ARCHIVE/f'full-view-refined-readout{suffix}'/'targets').glob('*.npz'))
        for path in paths:
            data=load_scene(path,suffix,geometry)
            idx=data['strict']
            owner=data['owner'][idx]
            region=gpu(data['groups']).float()
            with np.load(path,allow_pickle=False) as f:
                cam={s:f[s] for s in ('matched_cameras','odise_cameras','pixel_cameras')}
            cams={s:v[idx] for s,v in cam.items()}
            core = F.normalize(gpu(data['core']).float(), dim=1) if any((args.residual,args.size_gate,args.local_choice,args.view_repeat,args.neighbor_confidence,args.object_anchors)) else None
            gains = None
            if args.size_gate:
                frequency = {k:subsets['200'][k] for k in ('head','common','tail')}
                gains, diagnostics[path.stem] = odise_size_gains(data,path,suffix,geometry,cam,frequency)
            if args.neighbor_confidence:
                gains, diagnostics[path.stem] = neighbor_gains(data,path,geometry)
            mixes, clustered = None, None
            if args.local_choice:
                mixes, clustered, diagnostics[path.stem] = local_semantic_choices(data,cam,emean,args.batch)
            evidence = None
            if args.view_repeat:
                evidence, diagnostics[path.stem] = view_split(
                    path.stem,batch_name,manifest[path.stem],data,bases,covariance,args.batch)
            hist={n:{m:[] for m in arms} for n in VOCABS}
            selected = [(r,materialize_label(r,labelpath.parent)) for r in probes if r['scene']==path.stem]
            local=defaultdict(list)
            table_example = []
            begin,batch=0,args.batch
            while begin<len(idx):
                sl=slice(begin,begin+batch)
                try:
                    group=gpu(owner[sl]).long()
                    point = F.normalize(gpu(data['pixel'][sl]).float(),dim=1)
                    core_args = {}
                    if core is not None:
                        core_args = {'local_core':(core[group.clamp_min(0)],gpu(data['reliable'][idx[sl]])),
                                     'pixel_views':gpu(cams['pixel_cameras'][sl])}
                    if gains is not None:
                        core_args['odise_gains'] = {k:gpu(v[sl]) for k,v in gains.items()}
                    if mixes is not None:
                        core_args['local_mixes'] = {k:gpu(v[sl]) for k,v in mixes.items()}
                    if evidence is not None:
                        core_args['repeat_evidence'] = tuple(
                            gpu(evidence[k][sl]) for k in ('weight','control','score','repeat'))
                    if args.object_anchors:
                        core_args['odise_gains'] = {}
                    vec,(c,native),have = one_batch(region[group.clamp_min(0)], gpu(data['odise_points'][sl]).float(),
                                    group>=0, gpu(data['have_odise'][idx[sl]]),
                                    gpu(cams['matched_cameras'][sl]),gpu(cams['odise_cameras'][sl]),
                                    bases,covariance,point,**core_args)
                    if args.object_anchors:
                        q_out,_,_ = one_batch(
                            region[group.clamp_min(0)],gpu(data['odise_points'][sl]).float(),
                            group>=0,gpu(data['have_odise'][idx[sl]]),gpu(cams['matched_cameras'][sl]),
                            gpu(cams['odise_cameras'][sl]),alt_bases,covariance,point,**core_args)
                        vec['Objects365ScanNet'] = q_out['Residual075']
                    if clustered is not None:
                        vec.update(nudge_lseg(vec['Residual075'],point,
                                              {k:v[sl] for k,v in clustered.items()},bases,covariance))
                    current={}
                    for vocab,q in queries.items():
                        b,clip_bank,native_bank = native_queries[vocab]
                        odise = .65*standardize(c@clip_bank.T)+.35*standardize(native@native_bank.T)
                        current[vocab] = {
                            'LSeg':(point@b.T).argmax(1).short().cpu().numpy(),
                            'ODISE':odise.argmax(1).masked_fill(~have,-1).short().cpu().numpy(),
                            **{m:(x@(alt_queries[vocab] if m=='Objects365ScanNet' else q).T).argmax(1).short().cpu().numpy()
                               for m,x in vec.items()},
                        }
                    point_scores = {m:(x@(alt_attributes if m=='Objects365ScanNet' else attr_query).T).cpu()
                                    for m,x in vec.items()} if selected else {}
                except torch.cuda.OutOfMemoryError:
                    if batch<=512:
                        raise
                    batch//=2
                    torch.cuda.empty_cache()
                    continue
                if path.stem=='scene0011_00' and not any((args.size_gate,args.local_choice,args.view_repeat,args.neighbor_confidence,args.object_anchors)):
                    take = (owner[sl]==36) & data['reliable'][idx[sl]]
                    example_arm = 'Residual075' if args.residual else 'FixedLocal'
                    table_example.append(vec[example_arm][gpu(take)].half().cpu().numpy())
                for n in VOCABS:
                    for m,a in current[n].items():
                        hist[n][m].append(a)
                for m,a in point_scores.items():
                    local[m].append(a)
                begin+=batch
            counts[path.stem]={
                d:{n:{m:confusion(np.concatenate(a),idx,data['truth'][n],int(n),support).tolist()
                     for m,a in variants.items()} for n,variants in hist.items()}
                for d,support in (('full_scene',None),('shared_mask',data['reliable'][idx]))
            }
            if selected:
                attributes.extend(attribute_scores(data,selected,extras,{m:torch.cat(a) for m,a in local.items()}))
            if table_example:
                with np.load(source.ARCHIVE/f'full-view-mask-refine{suffix}'/path.name) as shape:
                    point_index = idx[(owner==36) & data['reliable'][idx]]
                    mask = shape['dual']==36
                    name = 'scene0011_00-mask36-f3d.npz' if args.residual else 'scene0011_00-mask36-calibrated.npz'
                    key = 'f3d' if args.residual else 'fused'
                    np.savez_compressed(args.out/name, mask=mask, soft=np.where(mask,shape['soft_dual'],0),
                                        known=shape['known'], uncertain=shape['uncertain_dual'],
                                        point_index=point_index, **{key:np.concatenate(table_example)})
            print(path.stem,flush=True)
    details={kind:{m:{'n':len(rows),'ranking':sum(a['metrics'][m]['contrast_win'] for a in rows)}
                   for m in feature_arms} for kind in ('part','color','material','texture')
             if (rows:=[x for x in attributes if x['kind']==kind])}
    result=dict(scenes=list(counts),metrics=summarize_counts(counts,subsets,arms),
                attribute_cases=attributes,attributes=details,counts_by_scene=counts,
                size_gate_diagnostics=diagnostics if args.size_gate else {},
                local_choice_diagnostics=diagnostics if args.local_choice else {},
                view_repeat_diagnostics=diagnostics if args.view_repeat else {},
                neighbor_diagnostics=diagnostics if args.neighbor_confidence else {},
                anchor_control=anchor_info,
                seconds=time.monotonic()-start,gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                fixed_setup='Historical V2 paired 768 projection and score calibration; single vector per point; all 25 scenes.')
    filename = ('inside-mask-size-gate.json' if args.size_gate else
                'inside-mask-residual.json' if args.residual else 'calibrated-local.json')
    if args.local_choice:
        filename = 'inside-mask-local-choice.json'
    if args.view_repeat:
        filename = 'inside-mask-view-repeat.json'
    if args.neighbor_confidence:
        filename = 'inside-mask-neighbor-confidence.json'
    if args.object_anchors:
        filename = 'anchor-control.json'
    (args.out/filename).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
