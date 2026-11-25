"""RegPix3D pipeline helpers from evaluate v4 core probe."""

from concurrent.futures import ThreadPoolExecutor

from contextlib import nullcontext

from dataclasses import dataclass

import numpy as np

from scipy.spatial import cKDTree

import torch

from torch.nn import functional as F

MIN_OVERLAP = 20

PIXEL_MARGIN = .05

NEIGHBORS = 12

NEIGHBOR_RADIUS = .30

@dataclass
class Frame:
    name: str
    camera: int
    ids: np.ndarray
    masks: np.ndarray
    embeddings: np.ndarray
    lookup: np.ndarray
    query: np.ndarray

def load_frames(evidence, manifest):
    frames = []
    for record in manifest['frames']:
        name = record['id']
        with np.load(evidence/f'mask-{name}.npz',allow_pickle=False) as saved:
            ids, masks, embedding = (saved[k] for k in ('ids','masks','embedding'))
        lookup = np.full(manifest['vertices'], -1, np.int32)
        lookup[ids] = np.arange(len(ids),dtype=np.int32)
        query = np.full(len(ids),-1,np.int32)
        if len(masks):
            claimed = masks.any(axis=0)
            query[claimed] = masks[:,claimed].argmax(axis=0)
        frames.append(Frame(name,record['camera'],ids,masks,embedding,lookup,query))
    return frames

def select_anchors(frames, seed, count):
    eligible = [(i,j) for i,view in enumerate(frames) for j,n in enumerate(view.masks.sum(axis=1)) if n>=100]
    rng = np.random.default_rng(seed)
    result = []
    frames_used = set()
    for index in rng.permutation(len(eligible)):
        frame, query = eligible[index]
        if frame in frames_used:
            continue
        result.append((frame,query))
        frames_used.add(frame)
        if len(result)==count:
            break
    return result

def normalized(vector):
    return vector / max(float(np.linalg.norm(vector)),1e-8)

def pixel_arrays(frames, evidence, reader):
    def load(frame):
        return np.load(evidence/f'pixel-{frame.name}.npy',allow_pickle=False)

    if reader is None:
        for frame in frames:
            yield frame, load(frame)
        return
    frames=iter(frames)
    frame=next(frames,None)
    if frame is None:
        return
    pending=reader.submit(load,frame)
    for next_frame in frames:
        values=pending.result()
        pending=reader.submit(load,next_frame)
        yield frame,values
        frame=next_frame
    yield frame,pending.result()

def load_pixel_banks(frames, vertices, evidence, *, bank_device='cuda', prefetch_io=False):
    cameras = sorted({frame.camera for frame in frames})
    bank = torch.empty((len(cameras),vertices,512),device=bank_device,dtype=torch.float16)
    have = np.zeros((len(cameras),vertices),bool)
    pooled = torch.zeros((vertices,512),device='cuda')
    with (ThreadPoolExecutor(max_workers=1) if prefetch_io else nullcontext()) as reader:
        for i,cam in enumerate(cameras):
            sums = torch.zeros_like(pooled)
            camera_frames=(frame for frame in frames if frame.camera == cam)
            for f,values in pixel_arrays(camera_frames,evidence,reader):
                feat = torch.as_tensor(values,device='cuda',dtype=torch.float32)
                sums.index_add_(0,torch.as_tensor(f.ids,device='cuda',dtype=torch.long),F.normalize(feat,dim=1))
                have[i,f.ids] = True
            group = F.normalize(sums,dim=1).half()
            bank[i].copy_(group)
            pooled += group
    return cameras, bank, pooled, have

def lseg_scores(xyz, points, core, exterior, banks):
    cameras, bank, total, have = banks
    geometric = np.zeros((len(cameras),len(points)),np.float32)
    available = np.zeros_like(geometric,dtype=bool)
    references = []
    for group in range(len(cameras)):
        other = (have.sum(axis=0) - have[group])>0
        inner = np.flatnonzero(core&other)
        outside = np.flatnonzero(exterior&other)
        test = np.flatnonzero(have[group,points])
        if min(len(inner),len(outside))<NEIGHBORS or not len(test):
            continue
        da, ia = cKDTree(xyz[inner]).query(xyz[points[test]],k=NEIGHBORS,distance_upper_bound=NEIGHBOR_RADIUS)
        db, ib = cKDTree(xyz[outside]).query(xyz[points[test]],k=NEIGHBORS,distance_upper_bound=NEIGHBOR_RADIUS)
        nearby = np.isfinite(da[:,-1]) & np.isfinite(db[:,-1])
        test, ia, ib = test[nearby], inner[ia[nearby]], outside[ib[nearby]]
        references.append((test, ia, ib))
        for start in range(0,len(test),2048):
            sl = slice(start,start+2048)
            a,b = (torch.as_tensor(p[sl],device='cuda',dtype=torch.long) for p in (ia,ib))
            if bank.is_cuda:
                inner_bank, outer_bank = bank[group,a], bank[group,b]
            else:
                inner_bank = bank[group,ia[sl]].to(total.device)
                outer_bank = bank[group,ib[sl]].to(total.device)
            ref_a = F.normalize(F.normalize(total[a]-inner_bank,dim=2).mean(dim=1),dim=1)
            ref_b = F.normalize(F.normalize(total[b]-outer_bank,dim=2).mean(dim=1),dim=1)
            f = bank[group,points[test[sl]]].to(total.device).float()
            geometric[group,test[sl]] = ((ref_a-ref_b)*f).sum(dim=1).cpu().numpy()
            available[group,test[sl]] = True
    count = available.sum(axis=0)
    score = np.divide(geometric.sum(axis=0),count,out=np.full(len(points),np.nan),where=count>0)
    positive = ((geometric>=PIXEL_MARGIN)&available).sum(axis=0)
    negative = ((geometric<=-PIXEL_MARGIN)&available).sum(axis=0)
    # Two independent camera groups and no strong opposite semantic observation.
    return score, count, (positive>=2)&(negative==0), (negative>=2)&(positive==0), references
