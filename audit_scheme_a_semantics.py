"""Audit zero IoUs, visual coverage, and teacher confusions on frozen Scheme A outputs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from audit_inputs import region_metadata
from evaluate import NYU20, labels_for_scene
from evaluate_scene_fusion import DEFAULT_TSV, load_vocabulary, scores
from project import ROOT

ARMS=('LSeg','LSegMesh','ODISE','ODISEGrouped','DualFixed','DualRegionRescue')


def next_counts(x, guess, classes):
    known=x>=0
    old=x[known]
    predicted=np.where(guess[known]>=0,guess[known],classes)
    return np.bincount(old*(classes+1)+predicted,minlength=classes*(classes+1)).reshape(classes,classes+1)


def audit(args, vocabulary):
    scene_manifest=json.loads((args.run/'summary.json').read_text())
    official=scene_manifest['pooled']['all']['semantic']
    sections={}
    output=[]
    metadata=Counter()
    cache_mappings={}
    frames=0
    for key,(names,_,_) in vocabulary.items():
        n=len(names)
        sections[key]=dict(full={a:np.zeros((n,n+1),np.int64) for a in ARMS},
                           visible={a:np.zeros((n,n+1),np.int64) for a in ARMS})
    for scene,reg in scene_manifest['scenes'].items():
        grow=Path(reg['batch']+'-grow')
        with np.load(grow/f'{scene}_geometry.npz') as geo:
            xyz=geo['xyz']
        gt,names,_=labels_for_scene(args.mesh,scene,xyz)
        verify_names=vocabulary['200'][2]
        inst=np.full(max(names)+2,-1,np.int16)
        for index,name in names.items():
            if name not in verify_names:
                raise ValueError(f'Raw category missing from mapping: {scene}, {name}')
            inst[index+1]=verify_names[name]
        gt200=inst[gt['instance']+1].astype(np.int32)
        gt20=np.full(len(xyz),-1,np.int32)
        for idx,nyu in enumerate(NYU20):
            gt20[gt['semantic20']==nyu]=idx
        data=json.loads((grow/'manifest.json').read_text())['scenes'][scene]
        for frame in data['frames']:
            f=ROOT/'odise_features'/scene/f'{frame}_odise.npz'
            with np.load(f,allow_pickle=False) as cache:
                assert set(cache.files)=={'masks','mask_embeddings','num_masks','info'}
                count=int(cache['num_masks'])
                assert cache['mask_embeddings'].shape==(count,256)
            info=region_metadata(f)
            assert len(info)==count
            actual=Counter(str(x['category_name']) for x in info)
            metadata.update(actual)
            for x in info:
                i,name=int(x['category_id']),str(x['category_name'])
                previous=cache_mappings.setdefault(i,name)
                if previous!=name:
                    raise ValueError(f'Cache category ID {i} maps to both {previous} and {name}')
            frames+=1
        with np.load(args.run/f'{scene}-predictions.npz') as record:
            known=record['visible']
            for k,labels in [('20',gt20),('200',gt200)]:
                count=len(vocabulary[k][0])
                for arm in ARMS:
                    guess=record[f'pred{k}_{arm}']
                    sections[k]['full'][arm]+=next_counts(labels,guess,count)
                    sections[k]['visible'][arm]+=next_counts(labels[known],guess[known],count)
    summary={}
    for k,section in sections.items():
        names,coarse_mapping,_=vocabulary[k]
        n=len(names)
        odise_counts=np.zeros(n,np.int64)
        for name,num in metadata.items():
            idx=coarse_mapping.get(name,-1)
            if idx>=0:
                odise_counts[idx]+=num
        detail={}
        for arm in ARMS:
            table=section['full'][arm]
            seen=section['visible'][arm]
            gt=table.sum(axis=1)
            visible=seen.sum(axis=1)
            pred=table[:,:n].sum(axis=0)
            tp=table[:,:n].diagonal()
            score=scores(np.stack((gt,pred,tp)))
            assert abs(score['miou']-official[k]['full'][arm]['miou'])<1e-12
            zeros=(gt>0)&(tp==0)
            detail[arm]=dict(**score,visible_miou=official[k]['visible'][arm]['miou'],
                             unknown_points=int(table[:,-1].sum()),
                             zero_classes=int(zeros.sum()),
                             zero_no_valid_projection=int((zeros&(visible==0)).sum()),
                             zero_has_projection_and_no_predicted_label=int((zeros&(visible>0)&(pred==0)).sum()),
                             zero_has_projection_and_label_without_overlap=int((zeros&(visible>0)&(pred>0)).sum()))
            for i,name in enumerate(names):
                distractors=table[i].copy()
                distractors[i]=0
                top=np.argsort(-distractors,kind='stable')[:3]
                wrong=[(names[j] if j<n else 'unpredicted',int(distractors[j])) for j in top if distractors[j]]
                seen_wrong=seen[i].copy()
                seen_wrong[i]=0
                best=np.argsort(-seen_wrong,kind='stable')[:3]
                wrong_seen=[(names[j] if j<n else 'unpredicted',int(seen_wrong[j]))
                            for j in best if seen_wrong[j]]
                output.append(dict(vocabulary=k,arm=arm,category=name,gt_vertices=int(gt[i]),
                                   gt_visible=int(visible[i]),predicted=int(pred[i]),true_positive=int(tp[i]),
                                   iou=score['per_class'][i],cache_mask_count=int(odise_counts[i]),
                                   largest_full_errors=json.dumps(wrong),
                                   largest_visible_errors=json.dumps(wrong_seen)))
        active=gt>0
        summary[k]=dict(classes_present=int(active.sum()),present_and_visible=int((visible>0).sum()),
                        absent_classes=int((~active).sum()),
                        vertices_labelled=int(gt.sum()),vertices_labelled_visible=int(visible.sum()),
                        geometric_macro_coverage_ceiling=float((visible[active]/gt[active]).mean()),
                        cached_class_count=int((odise_counts>0).sum()),
                        gt_classes_no_cached_odise_label=int((active&(odise_counts==0)).sum()),
                        teacher_metrics=detail)
    return dict(frames=frames,total_odise_regions=sum(metadata.values()),cached_names=dict(metadata),
                cache_category_zero=cache_mappings.get(0),labels=summary),output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('scene-miou-views24'))
    p.add_argument('--mesh',type=Path,default=Path('mesh'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--constants',type=Path,default=Path('scene-miou-results/scannet200_constants.py'))
    p.add_argument('--table',type=Path,default=DEFAULT_TSV)
    args=p.parse_args()
    data,rows=audit(args,load_vocabulary(args.constants,args.table))
    args.out.mkdir(exist_ok=True)
    (args.out/'semantic-audit.json').write_text(json.dumps(data,indent=2))
    with (args.out/'per-class-diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
