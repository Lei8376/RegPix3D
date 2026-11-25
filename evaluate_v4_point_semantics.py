"""RegPix3D pipeline helpers from evaluate v4 point semantics."""

import numpy as np

import torch

VOCABS = ('20', '200')

def region_observations(rows, pools, point_masks, camera_by_query):
    positions, queries = [], []
    offsets = np.r_[0, np.cumsum([len(ids) for ids in rows])]
    for start, ids, pool in zip(offsets, rows, pools):
        for query in pool:
            _, positions_in_a, _ = np.intersect1d(ids, point_masks[query], assume_unique=True,
                                                  return_indices=True)
            if len(positions_in_a):
                positions.append((positions_in_a + start).astype(np.int32))
                queries.append(np.full(len(positions_in_a), query, np.int32))
    if not positions:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    point_rows = np.concatenate(positions)
    query_ids = np.concatenate(queries)
    order = np.argsort(point_rows, kind='stable')
    point_rows, query_ids = point_rows[order], query_ids[order]
    _, cam = np.unique(camera_by_query, return_inverse=True)
    groups = 1 + int(cam.max())
    bins = point_rows.astype(np.int64) * groups + cam[query_ids]
    weights = (1. / np.bincount(bins)[bins]).astype(np.float32)
    return point_rows, query_ids, weights

def sum_region_observations(source, observation, start, stop):
    device = source.device
    point_rows, query_ids, weights = observation
    left, right = np.searchsorted(point_rows, (start, stop))
    acc = torch.zeros((stop-start, source.shape[1]), device=device, dtype=source.dtype)
    for s in range(left, right, 32768):
        e = min(s+32768, right)
        query = torch.as_tensor(query_ids[s:e], device=device)
        weight = torch.as_tensor(weights[s:e], device=device, dtype=source.dtype)
        rows = torch.as_tensor(point_rows[s:e]-start, device=device, dtype=torch.long)
        acc.index_add_(0, rows, source[query]*weight[:, None])
    return acc

def load_region_sources(base, scene, frames):
    clip, native = [], []
    for frame in frames:
        with np.load(base/'maskclip'/f'{scene}_{frame.name}.npz', allow_pickle=False) as z:
            feature = z['maskclip'].astype(np.float32)
        if feature.shape != (len(frame.embeddings), 768) or not np.isfinite(feature).all():
            raise ValueError(f'ODISE MaskCLIP shape mismatch {scene}/{frame.name}')
        clip.append(feature)
        native.append(frame.embeddings)
    return torch.as_tensor(np.concatenate((np.concatenate(clip), np.concatenate(native)), axis=1),
                           device='cuda', dtype=torch.float32)
