"""Project a fixed ScanNet seed to all view masks and compare three observed masks."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evaluate import labels_for_scene, match_anchor
from instance_view_fusion import merge_components, CONFIG
from project import ROOT, SCANNET


def frame_payload(scene,frame,projections):
    with np.load(projections/f'{scene}_{frame}_projection.npz') as d:
        ids,uv=d['vertex_id'],d['uv']
    with np.load(ROOT/'odise_features'/scene/f'{frame}_odise.npz') as d:
        raster=d['masks']
    return ids,np.rint(uv).astype(np.int32),raster


def scan_projections(scene,seed,relation,projections):
    history=[]
    for index,frame in enumerate(relation['frames']):
        ids,uv,raster=frame_payload(scene,frame,projections)
        visible_seed=np.isin(ids,seed,assume_unique=True)
        u,v=uv[visible_seed].T
        hits=raster[:,v,u].sum(axis=1)
        matches=[dict(mask=int(j),hits=int(hits[j])) for j in np.flatnonzero(hits)]
        history.append(dict(frame=frame,pose=relation['pose_cluster'][index],
                            visible=int(visible_seed.sum()),matches=matches))
    return history


def choose(history,source_frame):
    source=next(r for r in history if r['frame']==source_frame)
    distinct={source['pose']}
    selected=[]
    ordered=sorted(history,key=lambda r:(-r['visible'],r['frame']))
    for row in ordered:
        if row['pose'] in distinct or not row['matches']:
            continue
        max_hit=max(row['matches'],key=lambda r:(r['hits'],-r['mask']))
        selected.append(dict(frame=row['frame'],pose=row['pose'],visible=row['visible'],**max_hit))
        distinct.add(row['pose'])
        if len(selected)==3:
            break
    if len(selected)!=3:
        raise ValueError('Fewer than three distinct observing camera groups support the seed')
    return selected


def compare(picked,relation):
    by_id={name:i for i,name in enumerate(relation['observations'])}
    table={tuple(sorted((r['a'],r['b']))):r for r in relation['pairs']}
    keys=[f"{r['frame']}_{r['mask']}" for r in picked]
    pair_scores=[]
    for i,j in itertools.combinations(range(len(keys)),2):
        if keys[i] not in by_id or keys[j] not in by_id:
            continue
        r=table.get(tuple(sorted((by_id[keys[i]],by_id[keys[j]]))))
        if r is not None:
            pair_scores.append(dict(a=i,b=j,source=[keys[i],keys[j]],direct=r['direct'],
                                    witness=r['witness'],confidence={key:r['confidence'][key] for key in
                                     ('Geometry','ODISE','LSeg','Fusion')}))
    scores=np.array([p['confidence']['Fusion'] for p in pair_scores],dtype=float)
    found,_=merge_components(len(keys),np.ones(len(scores),bool),scores,pair_scores,
                             np.eye(len(keys),dtype=bool))
    return pair_scores,[[keys[i] for i in group] for group in found]


def independent_truth(scene,base,mesh,projections,keys,seed):
    with np.load(base/f'{scene}_geometry.npz') as g:
        xyz=g['xyz']
    tracks,names,_=labels_for_scene(mesh,scene,xyz)
    config=json.loads((base/'manifest.json').read_text())['config']
    ids=tracks['instance']
    truth={}
    for name in keys:
        frame=name.split('_')[0]
        with np.load(base/scene/f'{name}.npz') as data:
            anchor=data['anchor']
        with np.load(projections/f'{scene}_{frame}_projection.npz') as data:
            visible=data['vertex_id']
        gt,iou,overlap=match_anchor(anchor,visible,ids,config)
        truth[name]=dict(instance_id=gt,label=names.get(gt),anchor_iou=iou,overlap=overlap)
    seed_counts=Counter(ids[seed].tolist())
    return truth,dict(seed_counts)


def render_panels(scene,chosen,seed,projections,out):
    images=[]
    for row in chosen:
        frame,q=str(row['frame']),int(row['mask'])
        ids,uv,raster=frame_payload(scene,frame,projections)
        mask=raster[q]
        with Image.open(SCANNET/'scannet_2d'/scene/'color'/f'{frame}.jpg') as image:
            rgb=np.asarray(image.convert('RGB')).copy()
        rgb[mask]=(.68*rgb[mask]+.32*np.array([46,158,250])).astype(np.uint8)
        image=Image.fromarray(rgb)
        draw=ImageDraw.Draw(image)
        u,v=uv[np.isin(ids,seed,assume_unique=True)].T
        for x,y,inside in zip(u,v,mask[v,u]):
            color=(255,223,75) if inside else (248,75,80)
            draw.ellipse((int(x)-2,int(y)-2,int(x)+2,int(y)+2),fill=color)
        images.append(image)
    width,height=images[0].size
    page=Image.new('RGB',(2*width,2*(height+28)+32),'white')
    text=ImageDraw.Draw(page)
    text.text((8,8),f'{scene}    blue = selected mask    yellow = inside seed projection    red = outside',fill='black')
    for index,(row,image) in enumerate(zip(chosen,images)):
        left,top=index%2*width,32+index//2*(height+28)
        prefix='Seed' if index==0 else 'Candidate '+str(index)
        text.text((left+8,top+6),
                  f"{prefix}    frame {row['frame']}    mask {row['mask']}    {row['hits']}/{row['visible']} visible seed points",
                  fill='black')
        page.paste(image,(left,top+28))
    page.save(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','retrieval','projections','mesh','out'):
        parser.add_argument(f'--{arg}',type=Path,required=True)
    parser.add_argument('--scene',default='scene0169_00')
    parser.add_argument('--seed',default='880_12')
    args=parser.parse_args()
    args.out.mkdir()
    frame,query=args.seed.split('_')
    relation=json.loads((args.retrieval/f'{args.scene}.json').read_text())
    with np.load(args.base/args.scene/f'{args.seed}.npz') as data:
        seed=data['anchor']
    full=scan_projections(args.scene,seed,relation,args.projections)
    selected=choose(full,frame)
    predictions,groups=compare(selected,relation)
    # Only after the 3 masks and their predicted grouping are fixed, read ground truth.
    keys=[args.seed]+[f"{r['frame']}_{r['mask']}" for r in selected]
    truth,hist=independent_truth(args.scene,args.base,args.mesh,args.projections,keys,seed)
    render_panels(args.scene,[dict(frame=frame,mask=int(query),visible=len(seed),hits=len(seed)),
                             *selected],seed,args.projections,args.out/'projection.png')
    summary=dict(scene=args.scene,seed=args.seed,seed_vertices=len(seed),all_projections=full,
                 selected=selected,pair_scores=predictions,predicted_groups=groups,
                 grouping_threshold=CONFIG['edge_threshold'],gt_for_audit=truth,seed_gt_counts=hist)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(keys,groups,truth,hist)


if __name__=='__main__':
    main()
