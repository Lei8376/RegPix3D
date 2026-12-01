"""Ablate unique 3D mask edits and dual-teacher semantic readout on the same scenes."""

from project_paths import LABEL_TABLE

import argparse
import csv
import json
from pathlib import Path
import runpy
import time

import clip
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch

from audit_inputs import region_metadata
from evaluate import NYU20, labels_for_scene
from evaluate_unique_instances import boundaries, unique_mask_quality
from fuse import View, normalized
from instance_expand_graph import viewpoint_clusters
from layout_membership import text_cosines
from local_edge_cut import owners
from measure_projected_mask_disagreement import BATCHES, Frame, NYU20_NAMES, collection_for
from project import ROOT
from test_lseg_on_projected_disagreements import per_group

SHAPES = ('Geometry', 'MeshDistance', 'Shuffled', 'PixelRepair', 'ODISE')
SETTINGS = dict(pixel_margin=.20, mesh_edge_m=.055, region_visual_agreement=.55,
                region_visual_mix=.5, pixel_margin_scale=.025,
                odise_strength=1.6, odise_group_mix=.35, dense_mesh_mix=.35,
                min_agreed_cameras=2, confident_odise=.55, ambiguous_lseg_margin=.045,
                aligned_feature_mix=.50, weak_region_confidence=.25,
                strong_pixel_margin=.035)
DEFAULT_TSV = LABEL_TABLE


def load_vocabulary(constants, table):
    constants = runpy.run_path(str(constants))
    names = tuple(constants['CLASS_LABELS_200'])
    ids = list(constants['VALID_CLASS_IDS_200'])
    with table.open() as f:
        tsv = list(csv.DictReader(f, delimiter='\t'))
    raw_to_id = {r['raw_category']: int(r['id']) for r in tsv}
    if set(ids) - set(raw_to_id.values()):
        raise ValueError('ScanNet label table is missing official 200-class IDs')
    class_by_id = {k:i for i,k in enumerate(ids)}
    fine_map = {s:class_by_id.get(i,-1) for s,i in raw_to_id.items()}
    coarse_indices = {s:i for i,s in enumerate(NYU20)}
    coarse_map = {r['raw_category']:coarse_indices.get(int(r['nyu40id']),-1) for r in tsv}
    coarse_map.update({name:i for i,name in enumerate(NYU20_NAMES.values())})
    return {
        '200': (names, {name:i for i,name in enumerate(names)}, fine_map),
        '20': (tuple(NYU20_NAMES.values()), coarse_map, None),
    }


def text_bank(vocab):
    model,_ = clip.load('ViT-B/32', device='cuda', jit=False)
    with torch.inference_mode():
        texts={}
        for key,(names,_,_) in vocab.items():
            # The frozen LSeg text branch takes bare labels. Names first enter at readout.
            tokens=clip.tokenize(names).cuda()
            encoded=torch.cat([model.encode_text(t).float() for t in tokens.split(32)])
            texts[key]=torch.nn.functional.normalize(encoded,dim=1)
    del model
    torch.cuda.empty_cache()
    return texts


def ownership(folder, arm, count, vertices):
    own = np.full(vertices,-1,np.int32)
    for group in range(count):
        with np.load(folder/arm/f'{group}.npz') as m:
            pts=m['roi'][m['hard']]
        if (own[pts]>=0).any():
            raise ValueError('overlapping 3D masks')
        own[pts]=group
    return own


def shape_variant(base, proposals, graph):
    """Apply a unique mesh-constrained update preserving each base component's core."""
    final=base.copy()
    preferred=np.full(len(base),-np.inf,np.float32)
    preferred_group=np.full(len(base),-1,np.int32)
    for group, (add, scores, drop) in enumerate(proposals):
        final[drop]=-1
        stronger=scores>preferred[add]
        preferred[add[stronger]]=scores[stronger]
        preferred_group[add[stronger]]=group
    candidates=np.flatnonzero(preferred_group>=0)
    for group in np.unique(preferred_group[candidates]):
        core=np.flatnonzero(final==group)
        add=candidates[preferred_group[candidates]==group]
        if not len(core):
            continue
        points=np.r_[core,add]
        _,cc=connected_components(graph[points][:,points],directed=False)
        final[add[np.isin(cc[len(core):],cc[:len(core)])]]=group
    # A deletion cannot detach retained parts from one another inside an original component.
    for group, (_,_,drop) in enumerate(proposals):
        if not len(drop):
            continue
        vertices=np.flatnonzero(base==group)
        sub=graph[vertices][:,vertices]
        _,before=connected_components(sub,directed=False)
        keep=final[vertices]==group
        _,after=connected_components(sub[keep][:,keep],directed=False)
        components=np.unique(np.column_stack((before[keep],after)),axis=0)[:,0]
        bad,counts=np.unique(components,return_counts=True)
        restore=np.isin(before,bad[counts>1]) | ~np.isin(before,before[keep])
        final[vertices[restore]]=group
    return final


def shape_repair(scene,item,groups,views,base,xyz,graph,pose):
    frames={f:Frame(v.ids,[v.ids[m] for m in v.masks],v.ids[owners(v)>=0]) for f,v in views.items()}
    features={f:normalized(v.features-v.features.mean(axis=0)) if len(v.ids) else v.features
              for f,v in views.items()}
    no_truth=np.full(len(xyz),-1,np.int32)
    rng=np.random.default_rng(1701+int(scene[5:9]))
    proposals={k:[] for k in SHAPES[1:4]}
    for group,members in enumerate(groups):
        collection=collection_for(members,item)
        if len(collection)<2:
            for k in proposals:
                proposals[k].append((np.empty(0,int),np.empty(0),np.empty(0,int)))
            continue
        _,value,_=per_group(scene,group,0,collection,frames,views,features,pose,xyz,
                            no_truth,{0:'unlabelled'},rng,'unlabelled')
        good=value[(value[:,0]>0)&(value[:,1]==0)&(value[:,10]==1)]
        ids=good[:,14].astype(np.int32)
        available=base[ids]==-1
        owned=base[ids]==group
        plus=(good[:,12]==good[:,6])&(good[:,5]>=SETTINGS['pixel_margin'])
        minus=(good[:,13]==good[:,6])&(good[:,5]<=-SETTINGS['pixel_margin'])
        grow,shrink=int((available&plus).sum()),int((owned&minus).sum())
        proposals['PixelRepair'].append((ids[available&plus],good[available&plus,5],ids[owned&minus]))
        for k in ('MeshDistance','Shuffled'):
            scores=good[:,4] if k=='MeshDistance' else rng.permutation(good[:,5])
            # Same proposal budget and legal vertices for this group. Connectivity can reject updates.
            added=np.flatnonzero(available)
            dropped=np.flatnonzero(owned)
            added=added[np.argsort(-scores[added],kind='stable')[:grow]]
            dropped=dropped[np.argsort(scores[dropped],kind='stable')[:shrink]]
            proposals[k].append((ids[added],scores[added],ids[dropped]))
    return {k:shape_variant(base,p,graph) for k,p in proposals.items()}


def pixel_features(views, pose, vertices):
    features=np.zeros((vertices,512),np.float32)
    n=np.zeros(vertices,np.float32)
    for cam in sorted(set(pose.values())):
        summed=np.zeros_like(features)
        count=np.zeros(vertices,np.int16)
        for f,v in views.items():
            if pose[f]!=cam:
                continue
            summed[v.ids]+=v.features
            count[v.ids]+=1
        indices=np.flatnonzero(count)
        features[indices]+=normalized(summed[indices])
        n[indices]+=1
    ids=np.flatnonzero(n)
    features[ids]=normalized(features[ids])
    return features,n


def mask_conditioned_features(item, groups, views, labels, pose, regions, source):
    """Pool a point's appearance only in images whose mask belongs to its 3D group."""
    mapping={f:np.full(len(v.masks),-1,np.int32) for f,v in views.items()}
    for group,observations in enumerate(groups):
        for i in observations:
            row=item['candidates'][i]
            mapping[row['anchor_frame']][row['anchor_query']]=group
    pooled=np.zeros_like(source)
    cameras=np.zeros(len(source),np.int16)
    for cam in sorted(set(pose.values())):
        pieces=[]
        for f,v in views.items():
            if pose[f]!=cam:
                continue
            rows=np.flatnonzero(labels[f]>=0)
            coupled=mapping[f][labels[f][rows]]
            rows=rows[(coupled>=0)&(regions[v.ids[rows]]==coupled)]
            if len(rows):
                pieces.append((v,rows))
        if not pieces:
            continue
        ids=np.unique(np.concatenate([v.ids[rows] for v,rows in pieces]))
        local=np.zeros((len(ids),source.shape[1]),np.float32)
        for v,rows in pieces:
            local[np.searchsorted(ids,v.ids[rows])]+=v.features[rows]
        pooled[ids]+=normalized(local)
        cameras[ids]+=1
    fused=source.copy()
    supported=np.flatnonzero(cameras>=SETTINGS['min_agreed_cameras'])
    weight=SETTINGS['aligned_feature_mix']
    fused[supported]=normalized((1.-weight)*source[supported]+weight*normalized(pooled[supported]))
    return fused,cameras


def normalized_votes(scores, weights):
    return scores/np.maximum(weights[:,None],1.)


def region_votes(item, groups, categorical, conf, pose, classes):
    group=np.zeros((len(groups),classes),np.float32)
    for i, members in enumerate(groups):
        per_camera={}
        for j in members:
            r=item['candidates'][j]
            f,q=r['anchor_frame'],r['anchor_query']
            cat=categorical[f][q]
            if cat<0:
                continue
            values=per_camera.setdefault(pose[f], np.zeros(classes,np.float32))
            values[cat]=max(values[cat],conf[f][q])
        if per_camera:
            group[i]=np.mean([v/max(1.,v.sum()) for v in per_camera.values()],axis=0)
    return group


def projected_regions(views, pixel_owners, categorical, conf, classes, n):
    votes=np.zeros((n,classes),np.float32)
    flat=np.zeros_like(votes)
    weight=np.zeros(n,np.float32)
    for f,v in views.items():
        query=pixel_owners[f]
        ix=np.flatnonzero(query>=0)
        cat=categorical[f][query[ix]]
        good=cat>=0
        ids=v.ids[ix[good]]
        cat=cat[good]
        votes[ids,cat]+=conf[f][query[ix[good]]]
        flat[ids,cat]+=1.
        weight[ids]+=1.
    return normalized_votes(votes,weight),normalized_votes(flat,weight)


def mesh_mean(values, graph, observed):
    take=graph @ observed.astype(np.float32)
    return (graph @ values)/np.maximum(take[:,None],1),take


def region_visual_scores(features, logits, cams, regions):
    regional=np.zeros_like(logits)
    blend=np.zeros(len(logits),np.float32)
    for owner in np.unique(regions[regions>=0]):
        pts=np.flatnonzero(regions==owner)
        core=pts[cams[pts]>=2]
        if len(core)<8:
            continue
        proto=normalized(features[core].mean(axis=0))
        resemblance=np.einsum('ij,j->i',features[pts],proto)
        # Use the actual features of the core to retain the calibrated logit scale.
        regional[pts]=logits[core].mean(axis=0)
        blend[pts]=SETTINGS['region_visual_mix']*np.clip((resemblance-SETTINGS['region_visual_agreement'])/.30,0,1)
    return logits+(regional-logits)*blend[:,None]


def prior_for_owner(point, prior, owner):
    joined=np.zeros_like(point)
    assigned=owner>=0
    joined[assigned]=prior[owner[assigned]]
    has_point=point.max(axis=1)>0
    both=(joined.max(axis=1)>0)&has_point
    joined[~assigned|(~both&has_point)]=point[~assigned|(~both&has_point)]
    mix=SETTINGS['odise_group_mix']
    joined[both]=(1-mix)*point[both]+mix*joined[both]
    return joined


def verified_region_vote(views, pixel_owners, category, confidence, pose, proposed):
    """Count independent cameras with confident masks agreeing on the proposed class."""
    agreeing=np.zeros(len(proposed),np.int16)
    for cam in sorted(set(pose.values())):
        yes=np.zeros(len(proposed),bool)
        for f,v in views.items():
            if pose[f]!=cam:
                continue
            i=np.flatnonzero(pixel_owners[f]>=0)
            region=pixel_owners[f][i]
            vertex=v.ids[i]
            good=(category[f][region]==proposed[vertex])&(confidence[f][region]>=SETTINGS['confident_odise'])
            yes[vertex[good]]=True
        agreeing+=yes
    return agreeing


def predictions(item, views, pose, features, aligned, cams, gs, shapes, graph, metadata, indexed, bank):
    names,dictionary,_=indexed
    size=len(features)
    category={f:np.array([dictionary.get(r['category_name'],-1) for r in rows],np.int32)
              for f,rows in metadata.items()}
    confidence={f:np.array([r['score'] for r in rows],np.float32)
                for f,rows in metadata.items()}
    pixel_owners={f:owners(v) for f,v in views.items()}
    raw,equal=projected_regions(views,pixel_owners,category,confidence,len(names),size)
    geom_prior=region_votes(item,gs['Geometry'],category,confidence,pose,len(names))
    odise_prior=region_votes(item,gs['ODISE'],category,confidence,pose,len(names))
    logits,retries=text_cosines(features,bank)
    observed=cams>0
    dense=logits/SETTINGS['pixel_margin_scale']
    denoised,n=mesh_mean(dense,graph,observed)
    mesh_mix=SETTINGS['dense_mesh_mix']
    denoised=np.where((n>0)[:,None],(1-mesh_mix)*dense+mesh_mix*denoised,dense)
    strength=SETTINGS['odise_strength']
    result={}
    def emit(key, scores, known):
        prediction=scores.argmax(axis=1).astype(np.int16)
        prediction[~known]=-1
        result[key]=prediction
        return prediction
    stem=prior_for_owner(raw,odise_prior,shapes['ODISE'])
    emit('LSeg',dense,observed)
    emit('LSegMesh',denoised,observed)
    emit('ODISE',raw,raw.max(axis=1)>0)
    emit('ODISEEqual',equal,equal.max(axis=1)>0)
    emit('ODISEGrouped',stem,stem.max(axis=1)>0)
    emit('DualPoint',dense+strength*raw,observed)
    for arm in ('Geometry','MeshDistance','Shuffled','PixelRepair','ODISE'):
        prior=odise_prior if arm=='ODISE' else geom_prior
        o_prior=prior_for_owner(raw,prior,shapes[arm])
        context=region_visual_scores(features,logits,cams,shapes[arm])
        pooled=context/SETTINGS['pixel_margin_scale']
        if arm=='Geometry':
            fixed_pixel=context
            emit('LSegInODISEMask',pooled,observed)
            emit('DualFixedNoPool',dense+strength*o_prior,observed)
        suffix={'Geometry':'Fixed','MeshDistance':'Distance','Shuffled':'Shuffled',
                'PixelRepair':'Repair','ODISE':'Native'}[arm]
        out=emit('Dual'+suffix,pooled+strength*o_prior,observed)
        if arm=='PixelRepair':
            result['DualRepairFlat']=out.copy()
            for gid in np.unique(shapes[arm][shapes[arm]>=0]):
                pts=np.flatnonzero(shapes[arm]==gid)
                result['DualRepairFlat'][pts]=(pooled[pts]+strength*o_prior[pts]).mean(axis=0).argmax()
    scoped,extra=text_cosines(aligned,bank)
    retries+=extra
    scoped=region_visual_scores(aligned,scoped,cams,shapes['PixelRepair'])
    scale=SETTINGS['pixel_margin_scale']
    emit('LSegAlignedByMask',scoped,observed)
    pri=prior_for_owner(raw,geom_prior,shapes['PixelRepair'])
    emit('ODISEOnRepair',pri,pri.max(axis=1)>0)
    emit('DualAligned',scoped/scale+strength*pri,observed)
    wanted=pri.argmax(axis=1)
    agreement=verified_region_vote(views,pixel_owners,category,confidence,pose,wanted)
    maxima=np.partition(scoped,-2,axis=1)[:,-2:].copy()
    limit=SETTINGS['ambiguous_lseg_margin']
    uncertainty=np.clip(1-(maxima[:,1]-maxima[:,0])/limit,0,1)
    valid=agreement>=SETTINGS['min_agreed_cameras']
    influence=strength*uncertainty*valid
    emit('DualVerified',scoped/scale+influence[:,None]*pri,observed)
    switch=valid & (maxima[:,1]-scoped[np.arange(size),wanted]<limit)
    route=emit('DualVerifiedSwitch',scoped,observed)
    route[switch]=wanted[switch]
    # Use the stronger region teacher's labels first and let pixels fill its missing evidence.
    # The point-level semantic control has identical fallback without grouping or pixel pooling.
    for key,region,pixel in (('DualPointFallback',raw,dense),
                             ('DualRegionFallback',stem,dense),
                             ('DualRegionFallbackAligned',stem,scoped),
                             ('DualRepairFallback',pri,scoped)):
        use_region=region.max(axis=1)>0
        decision=emit(key,pixel,observed)
        decision[use_region]=region[use_region].argmax(axis=1)
    best=stem.argmax(axis=1)
    stable=verified_region_vote(views,pixel_owners,category,confidence,pose,best)
    confidence_peak=stem[np.arange(size),best]
    weak_region=(confidence_peak<SETTINGS['weak_region_confidence'])&(stable<2)
    for arm, pixel in (('DualRegionRescueRaw',logits),('DualRegionRescuePooled',fixed_pixel),
                       ('DualRegionRescue',scoped),('DualRegionRescueInterior',scoped)):
        peak=maxima if pixel is scoped else np.partition(pixel,-2,axis=1)[:,-2:].copy()
        pixel_clear=(peak[:,1]-peak[:,0])>=SETTINGS['strong_pixel_margin']
        editable=weak_region&pixel_clear
        if arm=='DualRegionRescueInterior':
            editable&=shapes['ODISE']>=0
        trust_region=(confidence_peak>0)&~editable
        prediction=emit(arm,pixel,observed)
        prediction[trust_region]=best[trust_region]
    return result,retries


def shape_metrics(truth,shapes,xyz,edges,visible,minimum):
    domain=(truth>=0)&visible
    valid_edges=edges[domain[edges].all(axis=1)]
    gt=boundaries(truth,valid_edges)
    result={}
    for key,owner in shapes.items():
        points=[np.flatnonzero(owner==g) for g in range(int(owner.max())+1)]
        metrics,_=unique_mask_quality(np.full(len(xyz),-1,np.int32),points,domain,truth,
                                      valid_edges,gt,xyz,.05,minimum)
        base=shapes['Geometry']
        metrics['adds']=int(((base<0)&(owner>=0)).sum())
        metrics['drops']=int(((base>=0)&(owner<0)).sum())
        result[key]=metrics
    return result


def semantic_counts(prediction,truth,classes,domain):
    mask=(truth>=0)&domain
    actual=truth[mask]
    guess=prediction[mask]
    supported=guess>=0
    correct=actual==guess
    return np.stack((np.bincount(actual,minlength=classes),
                     np.bincount(guess[supported],minlength=classes),
                     np.bincount(actual[correct],minlength=classes)))


def scores(data):
    actual,predicted,correct=data
    union=actual+predicted-correct
    iou=np.divide(correct,union,out=np.zeros(len(union),float),where=union>0)
    supported=actual>0
    return dict(miou=float(iou[supported].mean()),classes=int(supported.sum()),
                accuracy=float(correct.sum()/actual.sum()),coverage=float(predicted.sum()/actual.sum()),
                per_class=[float(a) if b else None for a,b in zip(iou,supported)])


def pool_summary(scenes, vocabulary):
    semantic={}
    for key,(names,_,_) in vocabulary.items():
        arms=list(next(iter(scenes.values()))['semantic'][key]['full'])
        semantic[key]={}
        for domain in ('full','visible'):
            semantic[key][domain]={arm:scores(sum(np.array(s['semantic'][key][domain][arm])
                                                    for s in scenes.values())) for arm in arms}
        semantic[key]['names']=list(names)
    shape={}
    for arm in SHAPES:
        r=[s['shape'][arm] for s in scenes.values()]
        totals={key:sum(t[key] for t in r) for key in r[0]}
        totals.update(best_iou=totals['best_iou_sum']/totals['gt_instances'],
                      boundary50=totals['boundary_sum']/max(1,totals['boundary_measured']),
                      recall50=totals['matched_50']/totals['gt_instances'],
                      precision50=totals['matched_50']/max(1,totals['pred_masks']))
        shape[arm]=totals
    return dict(semantic=semantic,shape=shape)


def run_scene(args, output, batch, scene, item, vocab, banks):
    start=time.monotonic()
    grow=Path(f'{batch}-grow')
    cache=Path(f'{batch}-instance-verified')/scene
    relation=json.loads((cache/'associations.json').read_text())
    groups=relation['groups']
    assert relation['observations']==[r['candidate'] for r in item['candidates']]
    with np.load(grow/f'{scene}_geometry.npz') as g:
        xyz,edges=g['xyz'],g['edges']
    vertices=len(xyz)
    a,b=edges[(np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)<=SETTINGS['mesh_edge_m'])].T
    graph=csr_matrix((np.ones(2*len(a),np.float32),(np.r_[a,b],np.r_[b,a])),shape=(vertices,vertices))
    pose=dict(zip(item['frames'],map(int,viewpoint_clusters(scene,item['frames']))))
    torch.cuda.reset_peak_memory_stats()
    views={f:View.load(scene,f,vertices,Path(f'{batch}-projection'),Path(f'{batch}-lseg'),None)
           for f in pose}
    if args.reuse_shapes:
        with np.load(args.reuse_shapes/f'{scene}-predictions.npz') as previous:
            shapes={k:previous[f'owner_{k}'] for k in SHAPES}
    else:
        shapes={k:ownership(cache,k,len(groups[k]),vertices) for k in ('Geometry','ODISE')}
        shapes.update(shape_repair(scene,item,groups['Geometry'],views,shapes['Geometry'],xyz,graph,pose))
    features,cams=pixel_features(views,pose,vertices)
    aligned,aligned_cameras=mask_conditioned_features(item,groups['Geometry'],views,
                {f:owners(v) for f,v in views.items()},pose,shapes['PixelRepair'],features)
    # Semantic query and class metadata are read after fixing all spatial assignments.
    meta={f:region_metadata(ROOT/'odise_features'/scene/f'{f}_odise.npz') for f in pose}
    all_preds={}
    retries=0
    for key,bank in banks.items():
        pred,extra=predictions(item,views,pose,features,aligned,cams,groups,shapes,graph,meta,vocab[key],bank)
        all_preds[key]=pred
        retries+=extra
    np.savez_compressed(output/f'{scene}-predictions.npz',visible=cams>0,
                        **{f'owner_{k}':v for k,v in shapes.items()},
                        **{f'pred{k}_{arm}':y for k,v in all_preds.items() for arm,y in v.items()})
    # Prediction artifacts are on disk before any GT is opened for this scene.
    track,names,_=labels_for_scene(args.mesh,scene,xyz)
    truth20=np.full(vertices,-1,np.int16)
    for i,k in enumerate(NYU20):
        truth20[track['semantic20']==k]=i
    instance=track['instance']
    lookup=np.full(max(names)+2,-1,np.int16)
    fine=vocab['200'][2]
    for i,name in names.items():
        lookup[i+1]=fine.get(name,-1)
    semantics={}
    for key,y in [('20',truth20),('200',lookup[instance+1])]:
        semantics[key]={which:{arm:semantic_counts(p,y,len(vocab[key][0]),domain).tolist()
                                for arm,p in all_preds[key].items()}
                        for which,domain in [('full',np.ones(vertices,bool)),('visible',cams>0)]}
    shape=shape_metrics(instance,shapes,xyz,edges,cams>0,40)
    return dict(batch=batch,shape=shape,semantic=semantics,visible=int((cams>0).sum()),
                vertices=vertices,mask_conditioned=int((aligned_cameras>=SETTINGS['min_agreed_cameras']).sum()),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,
                text_projection_oom_retries=retries,seconds=time.monotonic()-start)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--constants',type=Path,required=True)
    p.add_argument('--mesh',type=Path,default=Path('mesh'))
    p.add_argument('--table',type=Path,default=DEFAULT_TSV)
    p.add_argument('--reuse-shapes',type=Path)
    p.add_argument('--batches',nargs='+',default=BATCHES)
    p.add_argument('--scene',action='append')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    start=time.monotonic()
    vocab=load_vocabulary(args.constants,args.table)
    banks=text_bank(vocab)
    scenes={}
    for batch in args.batches:
        source=json.loads(Path(f'{batch}-grow/manifest.json').read_text())['scenes']
        used=json.loads(Path(f'{batch}-instance-verified/manifest.json').read_text())['scenes']
        for scene in used:
            if args.scene and scene not in args.scene:
                continue
            cache=args.out/f'{scene}-metrics.json'
            if cache.exists():
                scenes[scene]=json.loads(cache.read_text())
                continue
            result=run_scene(args,args.out,batch,scene,source[scene],vocab,banks)
            cache.write_text(json.dumps(result))
            scenes[scene]=result
            key=result['semantic']['200']['full']
            print(scene, {a:round(100*scores(np.asarray(key[a]))['miou'],2)
                          for a in ('LSeg','ODISE','DualPoint','DualFixed','DualRepair','DualVerified',
                                    'DualVerifiedSwitch')},
                  flush=True)
    splits={'all':scenes,
            'fresh':{s:r for s,r in scenes.items() if r['batch']=='fresh'},
            'other_batches':{s:r for s,r in scenes.items() if r['batch']!='fresh'}}
    pooled={k:pool_summary(z,vocab) for k,z in splits.items() if z}
    doc=dict(device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
             seconds=time.monotonic()-start,settings=SETTINGS,pooled=pooled,
             scenes={s:{k:v for k,v in t.items() if k!='semantic'} for s,t in scenes.items()})
    (args.out/'summary.json').write_text(json.dumps(doc,indent=2))


if __name__=='__main__':
    main()
