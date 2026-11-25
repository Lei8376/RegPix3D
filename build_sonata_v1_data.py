"""RegPix3D pipeline helpers from build sonata v1 data."""

import csv

from collections import deque

from concurrent.futures import ThreadPoolExecutor

from functools import partial

import json

from pathlib import Path

import runpy

import numpy as np

from PIL import Image

from scipy.spatial import cKDTree

import torch

from torch.nn import functional as F

from audit_mesh import load_labeled_mesh

from evaluate_scene_fusion import DEFAULT_TSV

from fetch_sonata_full_assets import RAW, transfer

from fuse import View, normalized

from instance_expand_graph import viewpoint_clusters

from project import scan_calibration

from replay_lseg_coverage import project_both

from sonata_full_data import DATASET, save_npz

CONSTANTS = Path('scene-miou-results/scannet200_constants.py')

def load_mesh(path):
    if '.labels.ply' in path.name:
        vertices, faces = load_labeled_mesh(path)
        return vertices['xyz'], vertices['rgba'][:, :3], faces
    with path.open('rb') as f:
        header = []
        for raw in f:
            line = raw.decode('ascii').strip()
            if line == 'end_header':
                break
            header.append(line)
        properties = [s for s in header if s.startswith('property ')]
        if header[:2] != ['ply', 'format binary_little_endian 1.0'] or properties != [
                'property float x','property float y','property float z',
                'property uchar red','property uchar green','property uchar blue','property uchar alpha',
                'property list uchar int vertex_indices']:
            raise ValueError(f'Unexpected mesh schema in {path}')
        counts = {k: int(v) for _, k, v in (s.split() for s in header if s.startswith('element '))}
        vertex_t = np.dtype([('coord', '<f4', (3,)), ('rgba', 'u1', (4,))])
        face_t = np.dtype([('n', 'u1'), ('indices', '<i4', (3,))])
        vertices = np.fromfile(f, vertex_t, counts['vertex'])
        faces = np.fromfile(f, face_t, counts['face'])
        if (len(vertices) != counts['vertex'] or len(faces) != counts['face']
                or not (faces['n'] == 3).all() or f.read(1) or faces['indices'].min() < 0
                or faces['indices'].max() >= len(vertices)):
            raise ValueError(f'Unexpected mesh data in {path}')
    return vertices['coord'], vertices['rgba'][:, :3], faces['indices']

def normal_vectors(xyz, faces):
    vectors = np.zeros_like(xyz)
    triangle = np.cross(xyz[faces[:, 1]] - xyz[faces[:, 0]], xyz[faces[:, 2]] - xyz[faces[:, 0]])
    for col in range(3):
        np.add.at(vectors, faces[:, col], triangle)
    valid = np.flatnonzero(np.linalg.norm(vectors, axis=1) > 1e-8)
    if not len(valid):
        raise ValueError('Mesh has no valid normals')
    missing = np.flatnonzero(np.linalg.norm(vectors, axis=1) <= 1e-8)
    if len(missing):
        vectors[missing] = vectors[valid[cKDTree(xyz[valid]).query(xyz[missing])[1]]]
    return normalized(vectors)

def packed(split, scene, mesh_xyz, faces):
    source = DATASET / 'scannet_3d' / split / f'{scene}_vh_clean_2.pth'
    fields = torch.load(source, map_location='cpu', weights_only=False)
    xyz, rgb = (np.asarray(x) for x in fields[:2])
    if not np.array_equal(xyz, mesh_xyz):
        raise ValueError(f'{scene}: mesh and packed point order differ')
    rgb = np.clip((rgb + 1) * 127.5, 0, 255).astype(np.float32)
    cloud = dict(coord=xyz, color=rgb, normal=normal_vectors(xyz, faces))
    if split == 'val':
        return cloud, np.asarray(fields[2])
    return cloud, None

def val_labels(scene, directory, mapping):
    segments = json.loads((directory / f'{scene}_vh_clean_2.0.010000.segs.json').read_text())
    groups = json.loads((directory / f'{scene}.aggregation.json').read_text())
    ids = np.asarray(segments['segIndices'], dtype=int)
    if (segments['sceneId'] != scene or groups['sceneId'].split('.')[-1] != scene
            or Path(groups['segmentsFile']).name.removeprefix('scannet.') !=
            f'{scene}_vh_clean_2.0.010000.segs.json'):
        raise ValueError(f'{scene}: annotation does not refer to this scene')
    by_segment = np.full(int(ids.max()) + 2, -1, np.int16)
    for group in groups['segGroups']:
        indices = np.asarray(group['segments'], dtype=int)
        indices = indices[(indices >= 0) & (indices <= ids.max())]
        by_segment[indices] = mapping.get(group['label'], -1)
    return by_segment[ids]

def prepare_val(scene, root, mapping, destination=None):
    directory = root / 'assets' / 'val' / scene
    mesh_path = directory / f'{scene}_vh_clean_2.labels.ply'
    surface, faces = load_labeled_mesh(mesh_path)
    cloud, packed20 = packed('val', scene, surface['xyz'], faces)
    nyu = np.asarray([1,2,3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36,39])
    mapped = np.full(len(packed20), -1, np.int16)
    for i, label in enumerate(nyu):
        mapped[surface['label'] == label] = i
    packed20 = np.where((packed20 >= 0) & (packed20 < 20), packed20, -1).astype(np.int16)
    label_disagreement = int((mapped != packed20).sum())
    fine = val_labels(scene, directory, mapping)
    other = {}
    if len(fine) != len(packed20):
        v2 = directory / 'v2'
        v2.mkdir(exist_ok=True)
        files = (f'{scene}_vh_clean_2.0.010000.segs.json', f'{scene}.aggregation.json')
        for filename in files:
            path = v2 / filename
            if not path.exists():
                transfer(scene, filename, path, releases=('v2',))
        fine = val_labels(scene, v2, mapping)
    if len(fine) != len(packed20):
        basename = f'{scene}_vh_clean_2.ply'
        for release in ('v2', 'v1'):
            standalone = directory / f'{release}-{basename}'
            if not standalone.is_file():
                try:
                    transfer(scene, basename, standalone, releases=(release,))
                except RuntimeError:
                    continue
            xyz, rgb, fac = load_mesh(standalone)
            if len(xyz) == len(fine):
                other = dict(coord200=xyz, color200=rgb.astype(np.float32),
                             normal200=normal_vectors(xyz, fac))
                break
        if not other:
            raise ValueError(f'{scene}: could not find official mesh for {len(fine)} ScanNet200 vertices')
    destination = root / 'val' / f'{scene}.npz' if destination is None else destination
    save_npz(destination, **cloud, **other, truth20=packed20, truth200=fine)
    return dict(vertices=len(packed20), vertices200=len(fine), valid20=int((packed20 >= 0).sum()),
                valid200=int((fine >= 0).sum()), separate_200_mesh=bool(other),
                packed_vs_mesh20_labels_disagree=label_disagreement)

def grid_features(grid, uv, size):
    image = torch.as_tensor(grid, device='cuda').float().permute(2, 0, 1)[None]
    coords = torch.as_tensor(uv, device='cuda', dtype=torch.float32)
    coords = 2 * (coords + .5) / coords.new_tensor(size) - 1
    return F.normalize(F.grid_sample(image, coords[None, None], padding_mode='border',
                                     align_corners=False)[0, :, 0].T, dim=1)

def release_idle_cuda_memory():
    mib = 2**20
    allocated = torch.cuda.memory_allocated() / mib
    reserved = torch.cuda.memory_reserved() / mib
    free, _ = torch.cuda.mem_get_info()
    released = 0.
    if reserved - allocated >= 1536 and (free / mib < 2048 or reserved > 9216):
        torch.cuda.empty_cache()
        released = max(0., reserved - torch.cuda.memory_reserved() / mib)
    return released

def visual_regions(encoder, image, raster):
    from export_odise_cached_maskclip import mask_vectors

    if not len(raster):
        return torch.empty((0, 768), dtype=torch.float32, device='cuda')
    src = torch.as_tensor(np.array(image), device='cuda').permute(2, 0, 1)[None].float() / 255
    masks = torch.as_tensor(raster, device='cuda').float() * 40 - 20
    for chunk in (24, 8, 2, 1):
        try:
            return mask_vectors(encoder, src, masks, chunk)
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
        torch.cuda.empty_cache()

def load_frame(candidate, xyz, calibration, size, read_masks, with_error=False):
    frame, rgb, depth, matrix, path = candidate
    dk, rk, depth_shift = calibration
    with Image.open(depth) as image:
        depth_m = np.asarray(image, dtype=np.float64) / depth_shift
    projection = project_both(xyz, matrix, depth_m, dk, rk, with_error=with_error)
    ids, uv, strict, loose = projection[:4]
    if not len(ids):
        return None
    raster = emb = None
    if read_masks and strict.any():
        with np.load(path, allow_pickle=False) as cache:
            raster, emb = cache['masks'], cache['mask_embeddings'].astype(np.float32)
        if raster.shape[1:] != depth_m.shape or raster.shape[1:] != size[::-1] or len(emb) != len(raster):
            raise ValueError(f'{path}: RGB, depth or ODISE raster mismatch')
    with Image.open(rgb) as im:
        image = im.convert('RGB')
    return (frame, ids, uv, strict, loose, image, raster, emb, *projection[4:])

def prepare_lseg_image(transform, image):
    return transform(image.resize((480, 480), Image.Resampling.BILINEAR))

def prefetched_frames(candidates, xyz, calibration, size, read_masks, lookahead, with_error=False,
                      prepare_image=None):
    def read(candidate):
        row = load_frame(candidate, xyz, calibration, size, read_masks, with_error)
        if row is not None and prepare_image is not None:
            row = (*row, prepare_image(row[5]))
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        source = iter(enumerate(candidates))
        pending = deque()
        for _ in range(lookahead):
            entry = next(source, None)
            if entry is None:
                break
            i, candidate = entry
            pending.append((i, pool.submit(read, candidate)))
        while pending:
            i, waiting = pending.popleft()
            result = waiting.result()
            entry = next(source, None)
            if entry is not None:
                nxt, candidate = entry
                pending.append((nxt, pool.submit(read, candidate)))
            if result is not None:
                yield i, result

def lseg_batches(net, transform, frames, limit, thermal, *, prepared=False):
    from export_dense import dense_grids

    pending = deque()
    retries = 0
    while True:
        while len(pending) < limit:
            item = next(frames, None)
            if item is None:
                break
            pending.append(item)
        if not pending:
            return
        thermal.check()
        batch = [pending.popleft() for _ in range(min(len(pending), limit))]
        try:
            images = torch.stack([row[-1] if prepared else prepare_lseg_image(transform, row[5])
                                  for _, row in batch])
            grids = dense_grids(net, images, 480, verify=False)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        else:
            yield batch, grids, retries
            retries = 0
            del grids
            continue
        torch.cuda.empty_cache()
        retries += 1
        limit = len(batch) // 2
        print(f'LSeg CUDA OOM, switching to {limit} image(s) per batch at 480 px', flush=True)
        pending.extendleft(reversed(batch))

def frame_inputs(scene, xyz, header, frame_limit, net, transform, encoder, thermal, frame_batch=1,
                 frame_hook=None, depth_hook=None, odise_cache=None, mask_only=False, prefetch_lseg=False):
    folder = DATASET / 'scannet_2d' / scene
    odise = (DATASET.parent / 'odise_features' if odise_cache is None else odise_cache) / scene
    candidates = []
    for p in sorted(odise.glob('*_odise.npz'), key=lambda p: int(p.name.split('_')[0])):
        frame = p.name.split('_')[0]
        rgb, depth, pose = (folder / sub / (frame + ext) for sub, ext in
                            (('color', '.jpg'), ('depth', '.png'), ('pose', '.txt')))
        if all(v.is_file() for v in (rgb, depth, pose)):
            matrix = np.loadtxt(pose)
            if (matrix.shape == (4, 4) and np.isfinite(matrix).all() and
                    np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-3)):
                candidates.append((frame, rgb, depth, matrix, p))
    if not candidates:
        raise ValueError(f'{scene}: no valid shared frame')
    if frame_limit and len(candidates) > frame_limit:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates) - 1, frame_limit, dtype=int)]
    cameras = viewpoint_clusters(scene, [r[0] for r in candidates])
    with Image.open(candidates[0][1]) as image:
        size = image.size
    dk, rk, depth_shift, _ = scan_calibration(header, size)
    field = torch.zeros((len(xyz), 512), device='cuda')
    dense = None if mask_only else torch.zeros_like(field)
    visible = np.zeros(len(xyz), bool)
    relative = visible.copy()
    views, projects, regions = [], [], []
    reduced = 0
    calibration = dk[:3, :3], rk[:3, :3], depth_shift
    precached = prefetched_frames(candidates, xyz, calibration, size, encoder is not None or mask_only,
                                  max(5, 2 * frame_batch), with_error=depth_hook is not None,
                                  prepare_image=partial(prepare_lseg_image, transform) if prefetch_lseg else None)
    finite = []
    release_idle_cuda_memory()
    for batch, (chunk, grids, retries) in enumerate(
            lseg_batches(net, transform, precached, frame_batch, thermal, prepared=prefetch_lseg), 1):
        reduced += retries
        finite.append(torch.isfinite(grids).all())
        for (i, row), grid in zip(chunk, grids):
            frame, ids, uv, strict, loose, image, raster, emb = row[:8]
            feature = grid_features(grid, uv, size)
            ids_cuda = torch.as_tensor(ids, device='cuda', dtype=torch.long)
            flags = [torch.as_tensor(a, device='cuda') for a in (strict, loose)]
            field.index_add_(0, ids_cuda[flags[0]], feature[flags[0]])
            if dense is not None:
                dense.index_add_(0, ids_cuda[flags[1]], feature[flags[1]])
            if frame_hook is not None:
                frame_hook(frame, int(cameras[i]), ids[strict], feature[flags[0]])
            if depth_hook is not None:
                depth_hook(frame, int(cameras[i]), ids, strict, loose, row[8], feature)
            del feature, ids_cuda, flags
            visible[ids[strict]] = True
            relative[ids[loose]] = True
            if raster is None:
                continue
            seen, coords = ids[strict], uv[strict]
            u, v = np.rint(coords).astype(int).T
            shape = raster[:, v, u]
            lookup = np.full(len(xyz), -1, dtype=np.int32)
            lookup[seen] = np.arange(len(seen), dtype=np.int32)
            views.append(View(frame, seen, lookup, shape, shape, normalized(emb),
                              np.arange(len(emb)), np.empty((0, 0), np.float32)))
            projects.append((coords, raster.shape[1:], int(cameras[i])))
            if encoder is not None:
                regions.append(visual_regions(encoder, image, raster))
        del grid, grids
        if batch % 32 == 0:
            release_idle_cuda_memory()
    if finite and not torch.stack(finite).all():
        raise ValueError(f'{scene}: nonfinite LSeg feature')
    if regions:
        offsets = np.cumsum([len(m) for m in regions[:-1]])
        regions = np.split(torch.cat(regions).cpu().numpy(), offsets)
    return views, projects, regions, visible, relative, field, dense, reduced

def gt_mapping():
    ids = runpy.run_path(str(CONSTANTS))['VALID_CLASS_IDS_200']
    index = {x: i for i, x in enumerate(ids)}
    mapping = {}
    with DEFAULT_TSV.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            mapping.setdefault(row['raw_category'], index.get(int(row['id']), -1))
    return mapping
