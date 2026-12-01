"""Audit semantic labels of disagreement between raw projected masks of one ScanNet instance."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from evaluate import labels_for_scene
from evaluate_unique_instances import anchor_truth
from inspect_projected_masks import frame_payload
from instance_expand_graph import viewpoint_clusters
from project import SCANNET

BATCHES=('fresh','reserve','confirmation','tiled-check')
TYPES=('all_views_agree','visibility_complement','co_visible_conflict',
       'conflict_other_mask','conflict_unassigned_only')
NYU20_NAMES=dict(zip((1,2,3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36,39),
                    ('wall','floor','cabinet','bed','chair','sofa','table','door','window','bookshelf',
                     'picture','counter','desk','curtain','refrigerator','shower curtain','toilet',
                     'sink','bathtub','other furniture')))


@dataclass
class Frame:
    ids: np.ndarray
    region_points: list
    assigned: np.ndarray


def mapped_frames(scene,item,projections):
    found={}
    for frame in item['frames']:
        ids,uv,raster=frame_payload(scene,frame,projections)
        u,v=uv.T
        inside=raster[:,v,u]
        found[frame]=Frame(ids,[ids[record] for record in inside],ids[inside.any(axis=0)])
    return found


def compute_masks(collection,frames):
    memberships=[]
    for frame,regions in collection.items():
        v=frames[frame]
        chosen=np.unique(np.concatenate([v.region_points[q] for q in regions]))
        memberships.append((frame,regions,chosen,v))
    universe=np.unique(np.concatenate([m[2] for m in memberships]))
    p=np.zeros(len(universe),np.int16)
    seen=np.zeros_like(p)
    opposing=np.zeros_like(p)
    for frame,regions,selected,view in memberships:
        yes=np.isin(universe,selected,assume_unique=True)
        visible=np.isin(universe,view.ids,assume_unique=True)
        annotated_mask=np.isin(universe,view.assigned,assume_unique=True)
        assert not np.any(yes & ~visible)
        p+=yes
        seen+=visible
        opposing+=annotated_mask & ~yes
    assert len(universe)==0 or p.min()>0
    diff=seen>p
    labels=dict(all_views_agree=(p==len(memberships)),
                visibility_complement=(~diff)&(p<len(memberships)),
                co_visible_conflict=diff,
                conflict_other_mask=diff&(opposing>0),
                conflict_unassigned_only=diff&(opposing==0))
    assert sum(np.count_nonzero(labels[k]) for k in TYPES[:3])==len(universe)
    return memberships,universe,labels


def instances_labels(points,truth,sem,names,target):
    label=Counter()
    relation=Counter()
    instance_counts=Counter()
    ids,counts=np.unique(truth[points],return_counts=True)
    for g,n in zip(ids,counts):
        gt=int(g)
        total=int(n)
        if gt<0:
            relation['unknown_instance']+=total
            missing=points[truth[points]<0]
            codes,sizes=np.unique(sem[missing],return_counts=True)
            for cat,amount in zip(codes,sizes):
                category=NYU20_NAMES.get(int(cat),'unknown_semantic')
                label[category]+=int(amount)
            continue
        name=names[gt]
        label[name]+=total
        instance_counts[str(gt)]+=total
        if gt==target:
            relation['target_instance']+=total
        elif name==names[target]:
            relation['same_class_other_instance']+=total
        else:
            relation['other_class']+=total
    return dict(relation=dict(relation),semantic=dict(label),instance=dict(instance_counts))


def pair_stats(memberships,truth,sem,names,target):
    out=[]
    for a,b in itertools.combinations(memberships,2):
        fa,qa,left,A=a
        fb,qb,right,B=b
        intersect=np.intersect1d(left,right,assume_unique=True)
        a_only=np.setdiff1d(left,right,assume_unique=True)
        b_only=np.setdiff1d(right,left,assume_unique=True)
        a_conflict=a_only[np.isin(a_only,B.ids,assume_unique=True)]
        b_conflict=b_only[np.isin(b_only,A.ids,assume_unique=True)]
        different=np.r_[a_conflict,b_conflict]
        absent=len(a_only)+len(b_only)-len(different)
        out.append(dict(a=fa,b=fb,a_masks=qa,b_masks=qb,a_support=len(left),b_support=len(right),
                        intersection=len(intersect),literal_symmetric_difference=len(a_only)+len(b_only),
                        visibility_only=absent,co_visible_disagree=len(different),
                        inside_a_outside_b=len(a_conflict),inside_b_outside_a=len(b_conflict),
                        conflict=instances_labels(different,truth,sem,names,target)))
    return out


def collection_for(ids,item):
    result=defaultdict(list)
    for i in ids:
        row=item['candidates'][i]
        result[row['anchor_frame']].append(row['anchor_query'])
    return result


def table_or_chair(name):
    word=set(name.split())
    return 'table' if ('table' in word or 'desk' in word) else 'chair' if 'chair' in word else 'other'


def plot_case(case,out,projections):
    # Three views show the same multi-view conflict points. No inferred part labels are used.
    images=[]
    scene=case['scene']
    target=case['target_points']
    wrong=case['outside_points']
    unknown=case['unknown_points']
    for row in case['masks']:
        frame=row['frame']
        ids,uv,raster=frame_payload(scene,frame,projections)
        m=raster[row['masks']].any(axis=0)
        with Image.open(SCANNET/'scannet_2d'/scene/'color'/f'{frame}.jpg') as source:
            rgb=np.asarray(source.convert('RGB')).copy()
        rgb[m]=(.72*rgb[m]+.28*np.array([65,141,242])).astype(np.uint8)
        photo=Image.fromarray(rgb)
        draw=ImageDraw.Draw(photo)
        for points,color in ((target,(63,234,95)),(wrong,(246,123,39)),(unknown,(214,214,214))):
            selected=np.isin(ids,points,assume_unique=True)
            for x,y in uv[selected]:
                draw.ellipse((int(x)-1,int(y)-1,int(x)+1,int(y)+1),fill=color)
        images.append(photo)
    w,h=images[0].size
    canvas=Image.new('RGB',(w*len(images),h+56),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((6,5),'Blue = projected mask     green = target conflict point     orange = other instance     gray = unknown',fill='black')
    for i,(item,pic) in enumerate(zip(case['masks'],images)):
        draw.text((i*w+6,29),f"{scene}  frame {item['frame']}   mask {','.join(map(str,item['masks']))}   {item['points']} points",fill='black')
        canvas.paste(pic,(i*w,56))
    canvas.save(out)


def accumulated(stats,record):
    stats['groups']+=1
    stats['union']+=record['union']
    stats['target_visible']+=record['target_visible']
    stats['target_recovered']+=record['target_recovered']
    for kind,row in record['strata'].items():
        stats[kind]+=row['count']


def run_batch(batch,mesh):
    base=Path(f'{batch}-grow')
    projected=Path(f'{batch}-projection')
    grouping=Path(f'{batch}-instance-verified')
    config=json.loads((base/'manifest.json').read_text())
    scene_data=config['scenes']
    manifest=json.loads((grouping/'manifest.json').read_text())
    groups=[]
    pairs=[]
    counts=Counter()
    categories=defaultdict(lambda: defaultdict(Counter))
    relations=defaultdict(lambda: defaultdict(Counter))
    sizes=defaultdict(Counter)
    example={}
    unique=Counter()
    for scene in manifest['scenes']:
        entry=scene_data[scene]
        with np.load(base/f'{scene}_geometry.npz') as d:
            xyz=d['xyz']
        tracks,names,_=labels_for_scene(mesh,scene,xyz)
        truth,sem=(tracks[k] for k in ('instance','semantic20'))
        anchors=anchor_truth(scene,entry,truth,projected,base,config['config'])
        old=json.loads((grouping/scene/'associations.json').read_text())
        assert [row['candidate'] for row in entry['candidates']]==old['observations']
        pure=[]
        for group_id,nodes in enumerate(old['groups']['Geometry']):
            collection=collection_for(nodes,entry)
            if len(collection)<2:
                counts['single_view_groups']+=1
                continue
            counts['multi_view_groups']+=1
            matched=anchors[nodes]
            if (matched<0).any() or not np.all(matched==matched[0]):
                counts['excluded_unknown_or_mixed']+=1
                continue
            pure.append((group_id,int(matched[0]),collection))
        if not pure:
            continue
        frames=mapped_frames(scene,entry,projected)
        pose=viewpoint_clusters(scene,entry['frames'])
        pose_id=dict(zip(entry['frames'],map(int,pose)))
        conflict_vertices=set()
        for group,target,collection in pure:
            memberships,union,strata=compute_masks(collection,frames)
            display=table_or_chair(names[target])
            visited=np.unique(np.concatenate([m[3].ids for m in memberships]))
            record=dict(scene=scene,group=group,target=target,target_category=names[target],cohort=display,
                        mask_views=len(memberships),union=len(union),
                        target_visible=int((truth[visited]==target).sum()),
                        target_recovered=int((truth[union]==target).sum()),
                        strata={})
            for kind,bits in strata.items():
                record['strata'][kind]=dict(count=int(bits.sum()),
                    **instances_labels(union[bits],truth,sem,names,target))
                for cohort in ('all',display):
                    categories[cohort][kind].update(record['strata'][kind]['semantic'])
                    relations[cohort][kind].update(record['strata'][kind]['relation'])
            for cohort in ('all',display):
                accumulated(sizes[cohort],record)
            groups.append(record)
            for row in pair_stats(memberships,truth,sem,names,target):
                pairs.append(dict(scene=scene,group=group,target=target,target_category=names[target],
                                  pose_independent=pose_id[row['a']]!=pose_id[row['b']],**row))
            conflict_vertices.update(union[strata['co_visible_conflict']].tolist())
            if display in ('chair','table') and len(collection)>=3:
                ordered=sorted(memberships,key=lambda m:(-len(m[2]),m[0]))
                three={}
                distinct=set()
                for f,q,_,_ in ordered:
                    if pose_id[f] in distinct:
                        continue
                    three[f]=q
                    distinct.add(pose_id[f])
                    if len(three)==3:
                        break
                if len(three)!=3:
                    continue
                masks,points,diagnosis=compute_masks(three,frames)
                disputed=points[diagnosis['co_visible_conflict']]
                valid=truth[disputed]
                inside=disputed[valid==target]
                outside=disputed[(valid>=0)&(valid!=target)]
                informal=min(len(inside),len(outside))
                if len(inside) and len(outside) and informal>example.get(display,{}).get('coverage',0):
                    example[display]=dict(scene=scene,group=group,target=target,category=names[target],
                        coverage=informal,union=len(points),strata={k:int(v.sum()) for k,v in diagnosis.items()},
                        masks=[dict(frame=f,masks=q,points=len(x)) for f,q,x,_ in masks],
                        pairs=pair_stats(masks,truth,sem,names,target),
                        semantics=instances_labels(disputed,truth,sem,names,target),
                        target_points=inside,outside_points=outside,unknown_points=disputed[valid<0])
        unique['scene_unique_conflict_vertices']+=len(conflict_vertices)
    return dict(groups=groups,pairs=pairs,counts=counts,category=categories,relation=relations,
                sizes=sizes,examples=example,unique=unique)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batches',nargs='+',default=BATCHES)
    args=parser.parse_args()
    args.out.mkdir()
    all_groups=[]
    all_pairs=[]
    counts=Counter()
    sizes=defaultdict(Counter)
    categories=defaultdict(lambda: defaultdict(Counter))
    relations=defaultdict(lambda: defaultdict(Counter))
    unique=Counter()
    examples={}
    started=time.monotonic()
    for batch in args.batches:
        log=run_batch(batch,args.mesh)
        all_groups.extend(dict(batch=batch,**r) for r in log['groups'])
        all_pairs.extend(dict(batch=batch,**r) for r in log['pairs'])
        counts.update(log['counts'])
        unique.update(log['unique'])
        for cohort,hist in log['sizes'].items():
            sizes[cohort].update(hist)
        for label,target in (('category',categories),('relation',relations)):
            for cohort,kinds in log[label].items():
                for kind,dist in kinds.items():
                    target[cohort][kind].update(dist)
        for cohort,case in log['examples'].items():
            if case['coverage']>examples.get(cohort,{}).get('coverage',0):
                examples[cohort]=dict(batch=batch,**case)
        print(batch,log['counts'],log['sizes']['all'],flush=True)
    summary=dict(counts=counts,unique=unique,cohorts=sizes,roles=relations,semantics=categories,
                 pair_total=len(all_pairs),seconds=time.monotonic()-started)
    for cohort,case in examples.items():
        plot_case(case,args.out/f'{cohort}-three-views.png',Path(f"{case['batch']}-projection"))
        for field in ('target_points','outside_points','unknown_points'):
            case.pop(field)
    summary['examples']=examples
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    with (args.out/'groups.jsonl').open('w') as handle:
        for row in all_groups:
            handle.write(json.dumps(row)+'\n')
    with (args.out/'mask-pairs.jsonl').open('w') as handle:
        for row in all_pairs:
            handle.write(json.dumps(row)+'\n')


if __name__=='__main__':
    main()
