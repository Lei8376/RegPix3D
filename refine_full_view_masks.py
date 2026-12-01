"""Revisit point ownership in fixed ScanNet groups using geometry and two visual teachers."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from instance_expand_graph import viewpoint_clusters
from project import ROOT
from replay_lseg_coverage import sample_features


ARMS = ('original', 'geometry', 'odise', 'lseg', 'dual', 'dual_conservative')
CONFIG = dict(core=.80, radius_m=.18, mesh_edge_m=.065, min_core=8, local_neighbors=8,
              min_feature_separation=.025, pixel_weight=.16, add_threshold=.60,
              switch_gap=.08, drop_threshold=.34, conservative_threshold=.65)


@dataclass
class Frame:
    name: str
    points: np.ndarray
    uv: np.ndarray
    raster_shape: tuple
    masks: np.ndarray
    embedding: np.ndarray
    query_group: np.ndarray
    pixel_query: np.ndarray
    lookup: np.ndarray
    camera: int


def frame_data(scene, item, groups, batch, vertices):
    membership = defaultdict(dict)
    cameras = viewpoint_clusters(scene, item['frames'])
    for group, members in enumerate(groups):
        for i in members:
            row = item['candidates'][i]
            membership[row['anchor_frame']][int(row['anchor_query'])] = group
    records = []
    for name, camera in zip(item['frames'], cameras):
        with np.load(Path(f'{batch}-projection') / f'{scene}_{name}_projection.npz') as saved:
            ids, uv = saved['vertex_id'], saved['uv']
        with np.load(ROOT / 'odise_features' / scene / f'{name}_odise.npz') as saved:
            raster = saved['masks']
            embedding = saved['mask_embeddings'].astype(np.float32)
        embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
        u, v = np.rint(uv).astype(np.int32).T
        masks = raster[:, v, u]
        pixel_query = np.full(len(ids), -1, np.int16)
        covered = masks.any(axis=0)
        if covered.any():
            pixel_query[covered] = masks[:, covered].argmax(axis=0)
        lookup = np.full(vertices, -1, np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)
        members = np.full(len(masks) + 1, -1, np.int32)
        for q, g in membership[name].items():
            members[q] = g
        records.append(Frame(name, ids, uv, raster.shape[1:], masks, embedding,
                             members, pixel_query, lookup, int(camera)))
    return records


def pixel_features(scene, batch, frames, vertices):
    scores = torch.zeros((vertices, 512), device='cuda')
    retries = 0
    for v in frames:
        if not len(v.points):
            continue
        grid = np.load(Path(f'{batch}-lseg') / f'{scene}_{v.name}_lseg.npy', mmap_mode='r')
        first, step = 0, 65536
        while first < len(v.points):
            last = min(first+step, len(v.points))
            try:
                vectors = sample_features(grid, v.uv[first:last], v.raster_shape[1], v.raster_shape[0])
                ids = torch.as_tensor(v.points[first:last], device='cuda', dtype=torch.long)
                scores.index_add_(0, ids, vectors)
            except torch.cuda.OutOfMemoryError:
                if step <= 128:
                    raise
                step //= 2
                retries += 1
            else:
                first = last
            finally:
                vectors = ids = None
            if first < last:
                torch.cuda.empty_cache()
    return F.normalize(scores, dim=1).half(), retries


def baseline_masks(folder, size, vertices):
    owner = np.full(vertices, -1, np.int32)
    soft = np.zeros(vertices, np.float32)
    support = np.zeros(vertices, np.int16)
    uncertain = np.zeros(vertices, bool)
    for g in range(size):
        with np.load(folder / 'ODISE' / f'{g}.npz') as d:
            hard = d['hard']
            pts = d['roi'][hard]
            if (owner[pts] >= 0).any():
                raise ValueError('Frozen group masks overlap')
            owner[pts], soft[pts], support[pts] = g, d['soft'][hard], d['views'][hard]
            uncertain[d['roi'][d['uncertain']]] = True
    return owner, soft, support, uncertain


def group_centers(members, frames):
    per_camera = defaultdict(list)
    for v, qs in members.items():
        per_camera[frames[v].camera].extend(frames[v].embedding[qs])
    pooled = {c: np.mean(e, axis=0) for c, e in per_camera.items()}
    return {c: normalized(np.mean([e for d, e in pooled.items() if d != c], axis=0))
            for c in pooled} if len(pooled) > 1 else {}


def normalized(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def candidates(rows, g, frames, owner, xyz):
    core = np.flatnonzero(owner == g)
    if not len(core):
        return core, np.empty(0)
    views = [frames[v].points[frames[v].masks[qs].any(axis=0)] for v, qs in rows.items()]
    raw = np.unique(np.concatenate([core, *views]))
    distance = cKDTree(xyz[core]).query(xyz[raw], k=1)[0]
    local = distance <= CONFIG['radius_m']
    return raw[local], distance[local]


def view_votes(g, rows, roi, frames, cameras):
    positive = np.zeros((len(cameras), len(roi)), np.float32)
    negative = np.zeros_like(positive)
    p_weight = np.zeros_like(positive)
    n_weight = np.zeros_like(positive)
    centers = group_centers(rows, frames)
    for i, qs in rows.items():
        v = frames[i]
        slot = cameras[v.camera]
        take = np.flatnonzero(v.lookup[roi] >= 0)
        at = v.lookup[roi[take]]
        obs_q = v.pixel_query[at]
        observed_group = v.query_group[obs_q]
        positive_q = v.masks[qs][:, at]
        yes = positive_q.any(axis=0)
        rival = (observed_group >= 0) & (observed_group != g) & ~yes
        positive[slot, take] += yes
        negative[slot, take] += rival
        center = centers.get(v.camera)
        if center is None:
            p_weight[slot, take] += yes
            n_weight[slot, take] += rival
            continue
        agreement = .35 + .65*np.clip((v.embedding[qs] @ center - .35)/.55, 0., 1.)
        positive_reliability = (positive_q * agreement[:, None]).max(axis=0)
        p_weight[slot, take] += positive_reliability
        alternative = v.embedding[obs_q[rival]] @ center
        n_weight[slot, take[rival]] += .45 + .55*np.clip((.85-alternative)/.55, 0., 1.)
    observed = positive+negative
    cam_counts = np.maximum(observed, 1.)
    p, n = (positive/cam_counts).sum(0), (negative/cam_counts).sum(0)
    wp, wn = (p_weight/cam_counts).sum(0), (n_weight/cam_counts).sum(0)
    return (p+.2)/(p+n+.4), (wp+.2)/(wp+wn+.4), (positive > 0).sum(0), (negative > 0).sum(0)


def local_pixel(roi, g, xyz, owner, soft, known, field, sorted_visible=None, selected=None):
    evidence = np.zeros(len(roi), np.float32)
    k = CONFIG['local_neighbors']
    core = np.flatnonzero((owner == g) & (soft >= CONFIG['core']))
    if len(core) < max(k,CONFIG['min_core']):
        return evidence, 0
    # Evaluate local exterior references, including currently unassigned observed surface.
    if sorted_visible is None:
        local = np.flatnonzero(known & (owner != g))
    else:
        x, point_ids = sorted_visible
        radius = CONFIG['radius_m']
        low = xyz[roi].min(axis=0).astype(np.float64) - radius
        high = xyz[roi].max(axis=0).astype(np.float64) + radius
        left, right = np.searchsorted(x, low[0]), np.searchsorted(x, high[0], side='right')
        nearby = point_ids[left:right]
        inside = ((xyz[nearby,1:]>=low[1:]) & (xyz[nearby,1:]<=high[1:])).all(axis=1)
        local = np.sort(nearby[inside & (owner[nearby]!=g)])
    d, _ = cKDTree(xyz[roi]).query(xyz[local], k=1, distance_upper_bound=CONFIG['radius_m'])
    local = local[(d >= .025) & np.isfinite(d)]
    if len(local) < k:
        local = np.flatnonzero((owner >= 0) & (owner != g) & (soft >= CONFIG['core']))
    if len(local) < k:
        return evidence, 0
    candidates = np.flatnonzero((owner[roi] != g) | (soft[roi] < CONFIG['core']))
    if selected is not None:
        candidates = np.intersect1d(candidates, selected, assume_unique=True)
    if not len(candidates):
        return evidence, 0
    da, a = cKDTree(xyz[core]).query(xyz[roi[candidates]], k=k)
    db, b = cKDTree(xyz[local]).query(xyz[roi[candidates]], k=k)
    pass_distance = (da[:, -1] <= .20) & (db[:, -1] <= .20)
    indices = candidates[pass_distance]
    a, b = a[pass_distance], b[pass_distance]
    start, step, retries = 0, 4096, 0
    while start < len(indices):
        rows = slice(start,start+step)
        batch = indices[rows]
        try:
            va = F.normalize(field[torch.as_tensor(core[a[rows]], device='cuda')].float().mean(1), dim=1)
            vb = F.normalize(field[torch.as_tensor(local[b[rows]], device='cuda')].float().mean(1), dim=1)
            feature = field[torch.as_tensor(roi[batch], device='cuda')].float()
            separation = 1.-(va*vb).sum(1)
            score = ((feature*(va-vb)).sum(1)/separation.clamp_min(.10)).clamp(-1.,1.)
            evidence[batch] = torch.where(separation>=CONFIG['min_feature_separation'],score,0.).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if step == 1:
                raise
            step //= 2
            retries += 1
        else:
            start += len(batch)
            continue
        torch.cuda.empty_cache()
    return evidence, retries


def dual_confidence_at_vertices(xyz, original, soft, visible, groups, anchor_index, frames, field,
                                vertex_ids, frozen_owner):
    """Recover FP32 scores only for changed vertices whose cached confidence straddles a cutoff."""
    cameras={c:i for i,c in enumerate(sorted({v.camera for v in frames}))}
    visible_ids=np.flatnonzero(visible)
    visible_ids=visible_ids[np.argsort(xyz[visible_ids,0],kind='stable')]
    sorted_visible=(xyz[visible_ids,0].astype(np.float64),visible_ids)
    confidence=np.empty(len(vertex_ids),np.float32)
    retries=0
    for g in np.unique(frozen_owner):
        locations=np.flatnonzero(frozen_owner==g)
        targets=vertex_ids[locations]
        rows=defaultdict(list)
        for i in groups[g]:
            view,query=anchor_index[i]
            rows[view].append(query)
        roi,distance=candidates(rows,g,frames,original,xyz)
        positions=np.searchsorted(roi,targets)
        if (positions>=len(roi)).any() or not np.array_equal(roi[positions],targets):
            return None,retries
        _,region,positives,_=view_votes(g,rows,roi,frames,cameras)
        pixel,extra=local_pixel(roi,g,xyz,original,soft,visible,field,sorted_visible,selected=positions)
        retries+=extra
        bonus=.17*np.minimum(positives[positions]/3.,1.)-.08*(distance[positions]/CONFIG['radius_m'])
        odise=(.80*region[positions]+bonus).astype(np.float32)
        confidence[locations]=(odise+CONFIG['pixel_weight']*pixel[positions]).clip(0.,1.)
    return confidence,retries


def connected_owners(proposed, original, graph, groups):
    out = proposed.copy()
    for g in range(groups):
        idx = np.flatnonzero(proposed == g)
        additions = original[idx] != g
        if not additions.any():
            continue
        _, cc = connected_components(graph[idx][:,idx], directed=False)
        keep = np.isin(cc[additions], cc[~additions])
        rejected = idx[additions][~keep]
        out[rejected] = original[rejected]
    return out


def run(scene, args, item):
    batch = args.batch
    with np.load(Path(f'{batch}-grow') / f'{scene}_geometry.npz') as data:
        xyz, edges, visible = data['xyz'],data['edges'],data['visibility'] > 0
    folder=Path(f'{batch}-instance-verified')/scene
    relation=json.loads((folder/'associations.json').read_text())
    if relation['observations'] != [r['candidate'] for r in item['candidates']]:
        raise ValueError(f'Anchor mapping differs for {scene}')
    groups=relation['groups']['ODISE']
    original, soft, used, uncertain=baseline_masks(folder,len(groups),len(xyz))
    frames=frame_data(scene,item,groups,batch,len(xyz))
    field,retries=pixel_features(scene,batch,frames,len(xyz))
    frame_index={f:i for i,f in enumerate(item['frames'])}
    anchor_index=[(frame_index[row['anchor_frame']], int(row['anchor_query']))
                  for row in item['candidates']]
    output,refine_retries=refine_ownership(xyz,edges,visible,original,soft,used,uncertain,
                                          groups,anchor_index,frames,field)
    np.savez_compressed(args.out/f'{scene}.npz',**output)
    return dict(groups=len(groups), frames=len(frames), retries=retries+refine_retries,
                edits={arm:int((output[arm]!=original).sum()) for arm in ARMS[1:]})


def refine_ownership(xyz,edges,visible,original,soft,used,uncertain,groups,anchor_index,frames,field):
    cameras={c:i for i,c in enumerate(sorted({v.camera for v in frames}))}
    retries=0
    a,b=edges[np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)<=CONFIG['mesh_edge_m']].T
    graph=csr_matrix((np.ones(2*len(a),bool),(np.r_[a,b],np.r_[b,a])),shape=(len(xyz),len(xyz)))
    arms=ARMS[1:]
    proposal={arm:original.copy() for arm in arms}
    best={arm:np.where(original>=0,soft*.80+.10,0.).astype(np.float32) for arm in arms}
    locked=(original>=0)&(soft>=CONFIG['core'])&~uncertain
    visible_ids=np.flatnonzero(visible)
    visible_ids=visible_ids[np.argsort(xyz[visible_ids,0],kind='stable')]
    sorted_visible=(xyz[visible_ids,0].astype(np.float64),visible_ids)
    best_incumbent={arm:np.zeros(len(xyz),np.float32) for arm in arms}
    events={arm:np.zeros(len(xyz),bool) for arm in arms}
    for g,group in enumerate(groups):
        rows=defaultdict(list)
        for i in group:
            view,query=anchor_index[i]
            rows[view].append(query)
        roi, distance=candidates(rows,g,frames,original,xyz)
        if not len(roi):
            continue
        geom, region, positives, negatives=view_votes(g,rows,roi,frames,cameras)
        pixel, extra=local_pixel(roi,g,xyz,original,soft,visible,field,sorted_visible)
        retries+=extra
        bonus=.17*np.minimum(positives/3.,1.)-.08*(distance/CONFIG['radius_m'])
        geometry=(.80*geom+bonus).astype(np.float32)
        odise=(.80*region+bonus).astype(np.float32)
        pixel_term=CONFIG['pixel_weight']*pixel
        scores=(geometry,odise,geometry+pixel_term,odise+pixel_term,odise+pixel_term)
        incumbent=original[roi]==g
        addable=~incumbent & ~locked[roi] & (positives>=1)
        for arm,score in zip(arms,scores):
            best_incumbent[arm][roi[incumbent]]=score[incumbent]
            events[arm][roi[incumbent]]=negatives[incumbent]>=2
            floor=CONFIG['conservative_threshold'] if arm=='dual_conservative' else CONFIG['add_threshold']
            applies=addable & (score>=floor)
            if arm=='dual_conservative':
                applies &= positives>=2
            better=applies & (score>best[arm][roi]+CONFIG['switch_gap']*(original[roi]>=0))
            pts=roi[better]
            proposal[arm][pts]=g
            best[arm][pts]=score[better]
    output=dict(original=original,soft_original=soft,known=visible,uncertain_original=uncertain)
    for arm in arms:
        values=proposal[arm]
        remove=(values==original)&(original>=0)&~locked&events[arm]&(best_incumbent[arm]<CONFIG['drop_threshold'])
        values[remove]=-1
        values=connected_owners(values,original,graph,len(groups))
        changed=values!=original
        confidence=np.clip(np.where(changed,best[arm],soft),0.,1.).astype(np.float32)
        confidence[values<0]=0.
        masks=np.where(changed, confidence < CONFIG['conservative_threshold'], uncertain)
        output.update({arm:values,f'soft_{arm}':confidence,f'uncertain_{arm}':masks})
    output['original_support']=used
    return output,retries


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',default='viewcap-all')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scene',nargs='+')
    args=p.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    start=monotonic()
    torch.cuda.reset_peak_memory_stats()
    items=json.loads((Path(f'{args.batch}-grow')/'manifest.json').read_text())['scenes']
    result={}
    for scene in args.scene or items:
        result[scene]=run(scene,args,items[scene])
        print(scene,result[scene],flush=True)
        (args.out/'manifest.json').write_text(json.dumps(dict(batch=args.batch, settings=CONFIG,
            uses_text=False, stored_soft_bounds=[0,1], scenes=result, seconds=monotonic()-start,
            peak_mib=torch.cuda.max_memory_allocated()/2**20),indent=2))


if __name__=='__main__':
    main()
