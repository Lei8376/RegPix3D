"""Measure repeatable LSeg details from disjoint sets of cached camera views."""

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_v2_fused_targets import gpu, score_whiten
from instance_expand_graph import viewpoint_clusters
from replay_lseg_coverage import sample_features


def lseg_projection(features, bases, covariance):
    return sum(score_whiten(features,cov[0]) @ w[0] for w,cov in zip(bases,covariance))


def view_split(scene, batch_name, info, data, bases, covariance, chunk):
    idx = data['strict']
    valid = data['reliable'][idx]
    groups = data['owner'][idx]
    index_in_strict = np.full(len(data['owner']), -1, dtype=np.int32)
    index_in_strict[idx] = np.arange(len(idx),dtype=np.int32)
    names = sorted([str(frame['frame']) for frame in info['frames']], key=int)
    camera = viewpoint_clusters(scene,names)
    camera_ids = np.unique(camera)
    first, second = (set(camera_ids[i::2]) for i in range(2))
    total = [torch.zeros((len(idx),512), device='cuda') for _ in range(2)]
    seen = np.zeros((2,len(idx)),np.int16)
    selected = []
    for c in sorted(first|second):
        fold = int(c in second)
        available = np.flatnonzero(camera==c)
        take = available[np.unique(np.linspace(0,len(available)-1,min(2,len(available)),dtype=int))]
        for at in take:
            name = names[at]
            selected.append({'frame':name,'camera_cluster':int(c),'split':fold})
            projection = batch_name.parent/f'{batch_name.name}-projection'/f'{scene}_{name}_projection.npz'
            with np.load(projection,allow_pickle=False) as obs:
                row = index_in_strict[obs['vertex_id']]
                keep = (row>=0) & valid[row.clip(min=0)]
                uv, row = obs['uv'][keep], row[keep]
            if not len(row):
                continue
            grid_path = batch_name.parent/f'{batch_name.name}-lseg'/f'{scene}_{name}_lseg.npy'
            grid = np.load(grid_path,allow_pickle=False,mmap_mode='r')
            # All scene caches were made with ScanNet's calibrated exported image size.
            size = info['calibration']['rgb_exported_size'] if 'rgb_exported_size' in info['calibration'] else (320,240)
            begin,step = 0,chunk
            while begin<len(row):
                sl=slice(begin,begin+step)
                try:
                    feat=sample_features(grid,uv[sl],*size)
                    total[fold].index_add_(0,gpu(row[sl]).long(),feat)
                except torch.cuda.OutOfMemoryError:
                    if step<=512:
                        raise
                    step//=2
                else:
                    begin+=step
                    continue
                finally:
                    feat=None
                torch.cuda.empty_cache()
            seen[fold,row]+=1
    return summarize_splits(data,total,seen,selected,bases,covariance,chunk)


def summarize_splits(data,total,seen,selected,bases,covariance,chunk):
    idx = data['strict']
    valid = data['reliable'][idx]
    groups = data['owner'][idx]
    both=np.flatnonzero((seen>0).all(0))
    owners=gpu(groups[both]).long()
    groups_n=len(data['groups'])
    count=torch.bincount(owners,minlength=groups_n)
    both=both[count[owners].cpu().numpy()>=16]
    owners=gpu(groups[both]).long()
    count=torch.bincount(owners,minlength=groups_n).clamp_min(1)
    centroids=[]
    for accumulator in total:
        center=torch.zeros((groups_n,512),device='cuda')
        for start in range(0,len(both),chunk):
            sl=slice(start,start+chunk)
            x=F.normalize(accumulator[gpu(both[sl]).long()],dim=1)
            center.index_add_(0,owners[sl],x)
        centroids.append(F.normalize(center/count[:,None],dim=1))
    repeat = torch.zeros((len(idx),768),device='cuda',dtype=torch.float16)
    coherence = np.zeros(len(idx),np.float32)
    for start in range(0,len(both),chunk):
        sl=slice(start,start+chunk)
        rows=gpu(both[sl]).long()
        x=[F.normalize(f[rows],dim=1) for f in total]
        center=[c[owners[sl]] for c in centroids]
        delta=[a-b for a,b in zip(x,center)]
        stable=F.cosine_similarity(*delta,dim=1).clamp(0,1)
        size=torch.minimum(*(d.norm(dim=1) for d in delta))
        strength=(stable*((size-.05)/.15).clamp(0,1))
        coherence[both[sl]]=strength.cpu().numpy()
        mapped=[lseg_projection(local,bases,covariance)-lseg_projection(c,bases,covariance)
                for local,c in zip(x,center)]
        repeat[rows]=(.5*(mapped[0]+mapped[1])).half()
    weight = np.zeros(len(idx),np.float32)
    weight[both]=.45*(coherence[both]-.40)
    control=np.zeros_like(weight)
    if len(both):
        control[both]=weight[both].mean()
    details={'frames':selected,'common_points':len(both),'reliable_points':int(valid.sum()),
             'supported_points':int((coherence>.4).sum()),
             'mean_repeatability':float(coherence[both].mean()) if len(both) else None}
    return {'score':coherence,'weight':weight,'control':control,'repeat':repeat},details
