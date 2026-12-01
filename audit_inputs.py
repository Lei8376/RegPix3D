"""Verify shared RGB raster, cached regions, and dense feature provenance for pilot frames."""

import argparse
import collections
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np
from PIL import Image

from project import ROOT, SCANNET


class ArrayMetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            return np._core.multiarray._reconstruct
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        raise pickle.UnpicklingError(f'Unexpected metadata type {module}.{name}')


def region_metadata(path):
    with zipfile.ZipFile(path) as archive, archive.open('info.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError(f'Unexpected metadata NPY schema in {path}')
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        if len(shape) != 1 or not dtype.hasobject or shape[0] > 100:
            raise ValueError(f'Unexpected region metadata in {path}')
        return ArrayMetadataUnpickler(stream).load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projection-summary', type=Path, required=True)
    parser.add_argument('--lseg', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    scenes = json.loads(args.projection_summary.read_text())['scenes']
    rows = []
    categories = collections.defaultdict(set)
    for scene, item in scenes.items():
        for row in item['frames']:
            frame = row['frame']
            path = ROOT / 'odise_features' / scene / f'{frame}_odise.npz'
            scene2d = SCANNET / 'scannet_2d' / scene
            with Image.open(scene2d / 'color' / f'{frame}.jpg') as rgb, Image.open(
                    scene2d / 'depth' / f'{frame}.png') as depth:
                hw = rgb.size[::-1]
                assert depth.size == rgb.size
            with np.load(path, allow_pickle=False) as data:
                masks = data['masks']
                embedding = data['mask_embeddings']
                if data.files != ['masks', 'mask_embeddings', 'num_masks', 'info']:
                    raise ValueError(f'Unexpected cached field set in {path}')
                if (masks.shape != (int(data['num_masks']), *hw) or masks.dtype != bool
                        or embedding.shape != (len(masks), 256) or not np.isfinite(embedding).all()):
                    raise ValueError(f'Incompatible region arrays in {path}')
            metadata = region_metadata(path)
            area = masks.sum(axis=(1, 2))
            if len(metadata) != len(masks) or not np.array_equal(area, [item['area'] for item in metadata]):
                raise ValueError(f'Cached metadata is out of order in {path}')
            for item in metadata:
                categories[int(item['category_id'])].add(str(item['category_name']))
            grid = np.load(args.lseg / f'{scene}_{frame}_lseg.npy', mmap_mode='r', allow_pickle=False)
            radii = np.linalg.norm(grid[::30, ::30].astype(np.float32), axis=2)
            if grid.shape != (240, 240, 512) or not np.allclose(radii, 1., atol=.005):
                raise ValueError(f'LSeg cache grid disagrees with dense export {scene}/{frame}')
            rows.append(dict(scene=scene, frame=frame, image_height_width=hw, masks=len(masks),
                             overlap_max=int(masks.sum(axis=0).max()), dtype=str(embedding.dtype),
                             embedding_norm_min=float(np.linalg.norm(embedding.astype(np.float32), axis=1).min()) if len(masks) else None,
                             categories=[str(item['category_name']) for item in metadata],
                             dense_feature_shape=grid.shape, dense_feature_dtype=str(grid.dtype)))
    args.out.write_text(json.dumps(dict(frames=rows, sampled_category_ids={
        str(key): sorted(values) for key, values in sorted(categories.items())}), indent=2))


if __name__ == '__main__':
    main()
