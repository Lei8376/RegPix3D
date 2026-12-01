"""Sweep ODISE share by point provenance while replaying the fixed V4 point field."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_b_merge_and_fill import mesh_distances
from evaluate_v4_core_probe import load_pixel_banks
from evaluate_v4_point_or_b import (
    BATCH, LOCAL_FILL_SHARE, ODISE_SHARE, choose_consensus, local_agreement,
    mapped_odise, per_camera_observations,
)
from evaluate_v4_point_selection import mesh_graph
from evaluate_v4_point_semantics import VOCABS, load_region_sources, sum_region_observations
from evaluate_v4_semantic_weights import inputs
from evaluate_v4_threshold_sweep import keys
from sonata_full_data import save_json
from sonata_teacher_readout import confusion, metrics


GRID = tuple(range(0, 101, 5))
CURRENT = {
    'multi_strong_independent': 60,
    'multi_other_independent': 60,
    'multi_repeated_views': 60,
    'single_A': 60,
    'resolved_conflict': 60,
    'unresolved_conflict': 0,
    'neighbor_fill': 30,
}
DEV = ('scene0518_00', 'scene0578_00')
DOMAINS = ('full', 'visible', 'common_visible')


def provenance(archive, choice, point_ids, camera_seen, offsets, strong, n):
    group = np.full(n, -1, np.int8)
    vertices = archive['a_vertices']
    np.testing.assert_array_equal(choice['chosen'], archive['selected_A_flat_row'])
    np.testing.assert_array_equal(choice['compatible_A'], archive['a_candidate_count'])
    np.testing.assert_array_equal(choice['cameras'], archive['a_camera_count'])
    np.testing.assert_array_equal(choice['extra_cameras'], archive['a_extra_camera_count'])
    np.testing.assert_array_equal(choice['conflict'], archive['semantic_conflict'][vertices])
    np.testing.assert_array_equal(choice['unresolved'], archive['unresolved'][vertices])
    reliable_members = choice['keep'] & np.repeat(strong, np.diff(offsets))
    strong_ids = point_ids[reliable_members]
    views = camera_seen[reliable_members]
    all_cameras = np.zeros((n, views.shape[1]), bool)
    np.logical_or.at(all_cameras, strong_ids, views)
    single_max = np.zeros(n, np.int16)
    np.maximum.at(single_max, strong_ids, views.sum(1).astype(np.int16))
    strong_count = np.bincount(strong_ids, minlength=n)
    multi_strong = (strong_count[vertices] >= 2) & (all_cameras.sum(1)[vertices] > single_max[vertices])
    has_conflict = choice['conflict']
    agree = ~has_conflict
    multi = choice['compatible_A'] >= 2
    independent = choice['extra_cameras'] > 0
    rules = {
        'multi_strong_independent': vertices[agree & multi_strong],
        'multi_other_independent': vertices[agree & multi & independent & ~multi_strong],
        'multi_repeated_views': vertices[agree & multi & ~independent],
        'single_A': vertices[agree & ~multi],
        'resolved_conflict': vertices[has_conflict & ~choice['unresolved']],
        'unresolved_conflict': vertices[choice['unresolved']],
        'neighbor_fill': np.flatnonzero(archive['local_refine']),
    }
    for i, (tag, ids) in enumerate(rules.items()):
        assert not (group[ids] >= 0).any(), tag
        group[ids] = i
    assert (group[vertices] >= 0).all()
    return rules, group


def projection_carriers(xyz, graph, visible):
    carrier = np.arange(len(xyz), dtype=np.int32)
    missing = np.flatnonzero(~visible)
    if len(missing):
        seen = np.flatnonzero(visible)
        _, _, source = dijkstra(mesh_distances(graph, xyz), indices=seen, directed=False,
                                min_only=True, return_predecessors=True)
        root = source[missing]
        disconnected = root < 0
        if disconnected.any():
            _, nearest = cKDTree(xyz[seen]).query(xyz[missing[disconnected]], k=1)
            root[disconnected] = seen[nearest]
        carrier[missing] = root
    return carrier


def decode_grid(pix, od, queries):
    result = {n: np.empty((len(GRID), len(pix)), np.int16) for n in VOCABS}
    for start in range(0, len(pix), 8192):
        end = min(start + 8192, len(pix))
        for n, q in queries.items():
            a = pix[start:end] @ q.T
            b = od[start:end] @ q.T
            for j, share in enumerate(GRID):
                opacity = share / 100.
                fused = (1-opacity) * a + opacity * b
                result[n][j, start:end] = fused.argmax(1).short().cpu().numpy()
    return result


@torch.inference_mode()
def run(scene, base, stage, pilot, v3, joint, queries):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    meta, frames, a, obs, kind, _ = inputs(stage, base, scene)
    n = meta['vertices']
    with np.load(stage/'mesh.npz', allow_pickle=False) as z:
        xyz = z['xyz']
    scene_dir = pilot/scene
    with np.load(scene_dir/'point_only-confidence.npz', allow_pickle=False) as z:
        archive = dict(z)
    with np.load(scene_dir/'predictions.npz', allow_pickle=False) as z:
        visible = z['visible']
        shared = visible & z['v3coverage']
        prev = {name:z[f'point_only_{name}'] for name in VOCABS}
    vectors = np.load(scene_dir/'point_only-f3d.npy', mmap_mode='r', allow_pickle=False)
    assert vectors.shape == (n, 768)
    np.testing.assert_array_equal(archive['feature_vertices'], np.arange(n))
    assert len(archive['confidence']) == n and np.isfinite(archive['confidence']).all()
    assert ((archive['confidence'] >= 0) & (archive['confidence'] <= 1)).all()
    finite = np.zeros(n, bool)
    for begin in range(0,n,8192):
        sl=slice(begin,begin+8192)
        finite[sl]=np.isfinite(vectors[sl]).all(1) & (np.abs(vectors[sl]).max(1)>0)
    if not finite.all():
        raise ValueError(f'{scene}: missing or invalid per-point features')
    np.testing.assert_array_equal(archive['unobserved'], ~visible)
    vertices = archive['a_vertices']
    point_ids = a['points']
    entries = keys(frames)
    cam = np.unique([frames[j].camera for j,_ in entries],return_inverse=True)[1].ravel()
    source = load_region_sources(base,scene,frames)
    camera_seen = np.zeros((len(point_ids), int(cam.max())+1), bool)
    camera_seen[obs[0],cam[obs[1]]] = True
    banks = load_pixel_banks(frames,n,stage)
    np.testing.assert_array_equal(visible, banks[-1].any(0))
    pixel = normalize(banks[2], dim=1)
    del banks
    modalities = torch.empty((len(point_ids),256),device='cuda')
    for start in range(0,len(point_ids),BATCH):
        end=min(len(point_ids),start+BATCH)
        modalities[start:end] = normalize(sum_region_observations(source[:,768:],obs,start,end),dim=1)
    agreement = local_agreement(xyz,point_ids,a['points_offsets'],kind,camera_seen.sum(1),pixel,
                                np.bincount(point_ids,minlength=n))
    choice = choose_consensus(point_ids,vertices,modalities,camera_seen,kind,agreement,None)
    del modalities
    groups, _ = provenance(archive,choice,point_ids,camera_seen,a['points_offsets'],
                           a['confidence']=='strong',n)
    regional = mapped_odise(joint,source,per_camera_observations(vertices,point_ids,choice['keep'],obs,cam,n),
                            len(vertices))
    extra = groups['neighbor_fill']
    sweep_ids = np.r_[vertices,extra]
    img = torch.cat([normalize(joint.pixel_only(pixel[rows]),dim=1)
                     for rows in np.array_split(sweep_ids,max(1,(len(sweep_ids)+8191)//8192))])
    # The measured pilot stored the affine .70*L + .30*O combination for
    # these points. Recover that exact local teacher rather than finding
    # a new neighborhood during a weight-only comparison.
    if len(extra):
        old = torch.as_tensor(np.array(vectors[extra]),device='cuda')
        borrowed = (old - (1-LOCAL_FILL_SHARE)*img[len(vertices):])/LOCAL_FILL_SHARE
        regional = torch.cat((regional,borrowed))
    decoded = decode_grid(img,regional,queries)
    row = np.full(n,-1,np.int32)
    row[sweep_ids]=np.arange(len(sweep_ids))
    carrier = projection_carriers(xyz,mesh_graph(stage,xyz),visible)
    for n in VOCABS:
        np.testing.assert_array_equal(prev[n],prev[n][carrier])
    domains={'full':np.ones(len(xyz),bool),'visible':visible,'common_visible':shared}
    # Ground truth is used after frozen evidence and all weights are decoded.
    with np.load(v3/'validation'/f'{scene}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['coord'],xyz)
        truth={n:z[f'truth{n}'] for n in VOCABS}
    delta={n:{} for n in VOCABS}
    baseline={n:{d:np.stack(confusion(prev[n][mask],truth[n][mask],int(n))) for d,mask in domains.items()}
              for n in VOCABS}
    mismatch=Counter()
    sizes={}
    for tag,ids in groups.items():
        visible_member=np.zeros(len(xyz),bool)
        visible_member[ids]=True
        influenced=visible_member[carrier]
        sizes[tag]=dict(direct=int(visible_member.sum()),propagated=int((influenced&~visible).sum()))
        for name in VOCABS:
            a=prev[name]
            y=truth[name]
            item={}
            for domain,available in domains.items():
                p=np.flatnonzero(influenced&available)
                positions=row[carrier[p]]
                predictions=decoded[name][:,positions]
                original=np.stack(confusion(a[p],y[p],int(name)))
                observations=np.stack([np.stack(confusion(v,y[p],int(name))) for v in predictions])
                ref=GRID.index(CURRENT[tag])
                unequal=predictions[ref]!=a[p]
                mismatch[name]+=int(unequal.sum()) if domain=='full' else 0
                if unequal.sum() > max(1,.0001*len(p)):
                    raise ValueError(f'{scene}/{tag}/{name}: replay differs from archived labels {unequal.sum()} times')
                observations[ref]=original
                item[domain]={'delta':observations-original,
                              'subgroup':observations, 'points_with_gt':int((y[p]>=0).sum())}
            delta[name][tag]=item
    report=dict(seconds=time.monotonic()-started,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                vertices=len(xyz),visible=int(visible.sum()),never_visible=int((~visible).sum()),
                no_mesh_evidence=int(archive['no_mesh_evidence'].sum()),weightable=sizes,
                visible_LSeg_only=int((visible&(row<0)).sum()),baseline_replay_mismatches=dict(mismatch))
    return baseline,delta,report


def add_scenes(scene_names, all_baseline, all_delta):
    baseline={n:{d:sum(all_baseline[s][n][d] for s in scene_names) for d in DOMAINS} for n in VOCABS}
    delta={n:{g:{d:{
        'delta':sum(all_delta[s][n][g][d]['delta'] for s in scene_names),
        'subgroup':sum(all_delta[s][n][g][d]['subgroup'] for s in scene_names),
        'points_with_gt':sum(all_delta[s][n][g][d]['points_with_gt'] for s in scene_names),
    } for d in DOMAINS} for g in CURRENT} for n in VOCABS}
    return baseline,delta


def read_metrics(c,n):
    return metrics(c,np.ones(int(n),bool))


def single_case(base,di):
    return {n:{g:{d:{
        'scores':{str(f):read_metrics(base[n][d]+di[n][g][d]['delta'][j],n)
                  for j,f in enumerate(GRID)},
        'point_accuracy':{str(f):float(int(di[n][g][d]['subgroup'][j,2].sum())/
                                      di[n][g][d]['points_with_gt'])
                          if di[n][g][d]['points_with_gt'] else None
                          for j,f in enumerate(GRID)},
        'points_with_gt':di[n][g][d]['points_with_gt'],
    } for d in DOMAINS} for g in CURRENT} for n in VOCABS}


def joint_policy(base,di,weights):
    return {n:{d:read_metrics(base[n][d]+sum(di[n][g][d]['delta'][GRID.index(w)]
                                            for g,w in weights.items()),n)
               for d in DOMAINS} for n in VOCABS}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--v3',type=Path,default=Path('/data/datasets/sonata-v3'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    joint=JointCalibration.from_file(args.v3/'inputs/joint-projection.npz')
    queries={n:normalize(q,dim=1) for n,q in joint.queries.items()}
    pilot=args.root/'point-or-b-semantic-pilot'
    val=args.root/'semantic-weight-ablation/heldout-anchors'
    test=tuple((val/'scenes.txt').read_text().split())
    baselines={}; deltas={}; stats={}
    for scenes,base in ((DEV,args.root/'all-view-anchors'),(test,val)):
        for s in scenes:
            baselines[s],deltas[s],stats[s]=run(s,base,args.evidence/s,pilot,args.v3,joint,queries)
            print(s,stats[s],flush=True)
            torch.cuda.empty_cache()
    study={}
    for name,scene_list in (('development',DEV),('heldout',test),('all',DEV+test)):
        baseline,delta=add_scenes(scene_list,baselines,deltas)
        study[name]=dict(scenes=scene_list, baseline=baseline,delta=delta,
                         per_group=single_case(baseline,delta))
    dev=study['development']['per_group']
    chosen={g:max(GRID,key=lambda a:(
        sum(dev[n][g]['full']['scores'][str(a)]['mIoU'] for n in VOCABS),
        -abs(a-CURRENT[g]),
    )) for g in CURRENT}
    arms={
        'current':CURRENT,
        'all_60_when_possible':dict.fromkeys(CURRENT,60),
        'frozen_by_development':chosen,
    }
    for case in (30,40,50,60,70,80):
        arms[f'normal_A_{case}']={g:case if g in ('multi_strong_independent','multi_other_independent',
                                'multi_repeated_views','single_A') else c for g,c in CURRENT.items()}
    for row in study.values():
        base=row.pop('baseline')
        delta=row.pop('delta')
        row['policies']={k:joint_policy(base,delta,w) for k,w in arms.items()}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    save_json(args.out,dict(grid_odise_percent=GRID,policy_weights=arms,study=study,scenes=stats,
                            objective='equal mean of ScanNet20 and ScanNet200 full scene mIoU, development only'))
    print('development-selected weights',chosen,flush=True)


if __name__=='__main__':
    main()
