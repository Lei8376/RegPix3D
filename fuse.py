"""RegPix3D pipeline helpers from fuse."""

from dataclasses import dataclass

import numpy as np

from PIL import Image

from scipy.special import expit

from project import ROOT, SCANNET

def normalized(values):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(length, 1e-8)

def interpolate_features(path, uv, image_size):
    grid = np.load(path, mmap_mode='r', allow_pickle=False)
    height, width, channels = grid.shape
    xy = np.clip((uv + .5) * (np.array([width, height]) / image_size) - .5,
                 0, [width - 1, height - 1])
    features = np.empty((len(uv), channels), np.float32)
    for start in range(0, len(uv), 2048):
        points = xy[start:start + 2048]
        left, top = points.astype(np.int32).T
        right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
        wx, wy = (points - np.column_stack((left, top))).astype(np.float32).T
        features[start:start + len(points)] = normalized(
            grid[top, left] * ((1 - wx) * (1 - wy))[:, None]
            + grid[top, right] * (wx * (1 - wy))[:, None]
            + grid[bottom, left] * ((1 - wx) * wy)[:, None]
            + grid[bottom, right] * (wx * wy)[:, None])
    if features.shape[1] != 512 or not np.isfinite(features).all():
        raise ValueError(f'Unexpected LSeg features in {path}')
    return features

@dataclass
class View:
    name: str
    ids: np.ndarray
    lookup: np.ndarray
    scores: np.ndarray
    masks: np.ndarray
    embeddings: np.ndarray
    query_ids: np.ndarray
    features: np.ndarray

    @classmethod
    def load(cls, scene, frame, num_vertices, projections, lseg, raw):
        with np.load(projections / f'{scene}_{frame}_projection.npz', allow_pickle=False) as data:
            ids, uv = data['vertex_id'], data['uv']
        lookup = np.full(num_vertices, -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)
        if len(ids) and (np.any(np.diff(ids) <= 0) or ids.min() < 0 or ids.max() >= num_vertices):
            raise ValueError(f'Invalid projection indices in {scene}/{frame}')
        u, v = np.rint(uv).astype(np.int32).T
        image = SCANNET / 'scannet_2d' / scene / 'color' / f'{frame}.jpg'
        with Image.open(image) as rgb:
            image_size = np.array(rgb.size)
        path = (raw / f'{scene}_{frame}_queries.npz' if raw else
                ROOT / 'odise_features' / scene / f'{frame}_odise.npz')
        with np.load(path, allow_pickle=False) as data:
            embeddings = data['mask_embeddings'].astype(np.float32)
            if raw:
                raster = data['mask_logits']
                scores = expit(raster[:, v, u].astype(np.float32)).astype(np.float16)
                query_ids = data['query_ids']
            else:
                raster = data['masks']
                scores = raster[:, v, u]
                query_ids = np.arange(int(data['num_masks']))
            if raster.shape[1:] != tuple(image_size[::-1]) or len(raster) != len(embeddings):
                raise ValueError(f'Masks and embeddings disagree in {path}')
        if (len(query_ids) != len(scores) or len(np.unique(query_ids)) != len(scores)
                or not np.isfinite(scores).all() or not np.isfinite(embeddings).all()):
            raise ValueError(f'Invalid teacher outputs in {path}')
        features = interpolate_features(lseg / f'{scene}_{frame}_lseg.npy', uv, image_size)
        return cls(frame, ids, lookup, scores, scores >= .5, normalized(embeddings), query_ids, features)
