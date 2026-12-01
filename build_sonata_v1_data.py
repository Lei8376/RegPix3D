"""Generate train-only V1 masks and continuous features, or prepare official val GT."""

import argparse

from project_paths import ODISE_CACHE
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gc
import json
from pathlib import Path
import runpy
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from audit_mesh import load_labeled_mesh
from audit_odise_candidate_recall import projected_anchors
from evaluate_scene_fusion import DEFAULT_TSV
from fetch_sonata_full_assets import RAW, transfer
from fuse import View, normalized
from instance_expand_graph import viewpoint_clusters
from project import scan_calibration
from refine_full_view_masks import refine_ownership
from replay_lseg_coverage import project_both
from sonata_full_data import DATASET, OUTPUT, ROOT, ThermalGuard, save_json, save_npz, split_lists
from sweep_odise_upstream_caps import associate, baseline, graph_for, refiner_frames
from sonata_teacher_readout import load_banks, save_predictions

CONSTANTS = Path('scene-miou-results/scannet200_constants.py')
PILOT = Path('student-pilot')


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


def camera_mean(embeddings, groups, nodes, cameras):
    output = []
    for group in groups:
        slots = {}
        for j in group:
            n = nodes[j]
            slots.setdefault(cameras[n.view], []).append(embeddings[n.view][n.query])
        mean = np.mean([np.mean(v, axis=0) for v in slots.values()], axis=0)
        output.append(mean)
    return normalized(np.asarray(output, dtype=np.float32)).astype(np.float16)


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
    odise = (ODISE_CACHE if odise_cache is None else odise_cache) / scene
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


def semantic_cache(field, dense, visible, relative):
    indices = np.flatnonzero(relative | visible)
    features = np.empty((len(indices), field.shape[1]), dtype=np.float16)
    offset, batch = 0, 8192
    while offset < len(indices):
        ids = indices[offset:offset+batch]
        try:
            device_ids = torch.as_tensor(ids, device=field.device)
            use_relative = torch.as_tensor(relative[ids], device=field.device)
            features[offset:offset+len(ids)] = F.normalize(
                torch.where(use_relative[:, None], dense[device_ids], field[device_ids]), dim=1
            ).half().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch //= 2
        else:
            offset += len(ids)
            continue
        torch.cuda.empty_cache()
    return indices.astype(np.int32), features


def fuse_projected_masks(scene, xyz, edges, views, projects, maskclip, visible, field,
                         *, anchors=None, use_all_points=True):
    if anchors is None:
        mesh_graph = graph_for(xyz, edges)
        anchors = [projected_anchors(v.masks, v.ids, mesh_graph) for v in views]
    if not any(len(points) for rows in anchors for points in rows):
        raise ValueError(f'{scene}: all ODISE regions are below the 40-point anchor condition')
    cameras = [p[2] for p in projects]
    nodes, groups, masks, association = associate(
        xyz, views, anchors, np.asarray(cameras), use_all_points=use_all_points)
    original, soft, used, uncertain = baseline(masks, len(xyz))
    frames = refiner_frames(projects, views, nodes, groups)
    index = [(n.view, n.query) for n in nodes]
    final, oom = refine_ownership(xyz, edges, visible, original, soft, used, uncertain,
                                  groups, index, frames, field)
    owners = final['dual']
    valid = visible & ~final['uncertain_dual'] & (owners >= 0)
    if not valid.any() or (owners[~visible] >= 0).any():
        raise ValueError(f'{scene}: invalid supervision domain')
    mask = dict(owner=owners, soft=final['soft_dual'].astype(np.float16), known=visible,
                uncertain=final['uncertain_dual'], frames=np.asarray([v.name for v in views]),
                group_native=camera_mean([v.embeddings for v in views], groups, nodes, cameras),
                group_clip=camera_mean(maskclip, groups, nodes, cameras))
    return mask, dict(**association, mask_supervision=int(valid.sum()), refine_oom=oom)


def prepare_train(scene, root, frame_limit, net, transform, encoder, thermal, semantic_points=None,
                  banks=None, split='train', frame_batch=1, odise_cache=None):
    directory = root / 'assets' / split / scene
    local = RAW / scene / f'{scene}_vh_clean_2.labels.ply'
    if split == 'val':
        mesh_path = directory / f'{scene}_vh_clean_2.labels.ply'
    else:
        mesh_path = local if local.is_file() else directory / f'{scene}_vh_clean_2.ply'
    mesh, rgb, faces = load_mesh(mesh_path)
    source_is_alternate = False
    try:
        cloud, _ = packed(split, scene, mesh, faces)
    except ValueError:
        standalone = directory / f'{scene}_vh_clean_2.ply'
        if not standalone.is_file():
            transfer(scene, standalone.name, standalone)
        if standalone != mesh_path:
            mesh, rgb, faces = load_mesh(standalone)
        cloud = dict(coord=mesh, color=rgb.astype(np.float32), normal=normal_vectors(mesh, faces))
        source_is_alternate = True
    xyz = cloud['coord']
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 0, 2]].reshape(-1, 2), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    views, projects, maskclip, visible, relative, field, dense, reductions = frame_inputs(
        scene, xyz, directory / f'{scene}.sens-header', frame_limit, net, transform, encoder, thermal, frame_batch,
        odise_cache=odise_cache)
    if not views or not visible.any():
        raise ValueError(f'{scene}: no strict depth-visible vertices')
    pixel_ids, pixel = semantic_cache(field, dense, visible, relative)
    if semantic_points is not None and len(pixel_ids) > semantic_points:
        rng = np.random.default_rng(int(scene[5:9]) * 100 + int(scene[-2:]))
        take = np.sort(rng.choice(len(pixel_ids), semantic_points, replace=False))
        pixel_ids, pixel = pixel_ids[take], pixel[take]
    if banks is None:
        del dense
    else:
        dense = F.normalize(dense, dim=1).half()
    field = F.normalize(field, dim=1).half()
    projection_seconds = time.monotonic() - start
    mask, association = fuse_projected_masks(scene, xyz, edges, views, projects, maskclip, visible, field)
    if split == 'train':
        save_npz(root / 'train' / f'{scene}.npz', **cloud, **mask, pixel_idx=pixel_ids, pixel=pixel)
    if banks is not None:
        save_predictions(root / 'teacher-predictions' / split / f'{scene}.npz', field, dense,
                         visible, relative, mask['owner'], mask['group_clip'], mask['group_native'], banks)
    return dict(**association, alternate_mesh=source_is_alternate, vertices=len(xyz), frames=len(views), visible=int(visible.sum()),
                pixel_supervision=len(pixel_ids), lseg_resolution_retries=reductions, projection_seconds=projection_seconds,
                seconds=time.monotonic()-start, gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def replay_teacher(scene, root, frame_limit, net, transform, thermal, banks, frame_batch=1):
    start = time.monotonic()
    target = root / 'train' / f'{scene}.npz'
    with np.load(target, allow_pickle=False) as f:
        xyz, owners, expected, clip, native = (f[k] for k in
            ('coord', 'owner', 'known', 'group_clip', 'group_native'))
    header = root / 'assets' / 'train' / scene / f'{scene}.sens-header'
    _, _, _, strict, relative, field, dense, reductions = frame_inputs(
        scene, xyz, header, frame_limit, net, transform, None, thermal, frame_batch)
    if not np.array_equal(strict, expected):
        raise ValueError(f'{scene}: replayed strict visibility differs from the finalized mask target')
    save_predictions(root / 'teacher-predictions' / 'train' / f'{scene}.npz',
                     F.normalize(field, dim=1).half(), F.normalize(dense, dim=1).half(),
                     strict, relative, owners, clip, native, banks)
    return dict(replayed_teacher=True, vertices=len(xyz), visible=int(strict.sum()),
                lseg_resolution_retries=reductions, seconds=time.monotonic() - start)


def ready(root, split, scene):
    if split == 'teacher-val':
        return (ready(root, 'val', scene) and (root / 'val' / f'{scene}.npz').is_file()
                and (root / 'assets' / 'val' / scene / f'{scene}.sens-header').is_file())
    directory = root / 'assets' / split / scene
    if split == 'val':
        return all((directory / f'{scene}{suffix}').is_file() for suffix in (
            '_vh_clean_2.labels.ply', '.aggregation.json', '_vh_clean_2.0.010000.segs.json'))
    return ((directory / f'{scene}.sens-header').is_file() and
            ((directory / f'{scene}_vh_clean_2.ply').is_file() or
             (RAW / scene / f'{scene}_vh_clean_2.labels.ply').is_file()))


def gt_mapping():
    ids = runpy.run_path(str(CONSTANTS))['VALID_CLASS_IDS_200']
    index = {x: i for i, x in enumerate(ids)}
    mapping = {}
    with DEFAULT_TSV.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            mapping.setdefault(row['raw_category'], index.get(int(row['id']), -1))
    return mapping


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=('train', 'val', 'teacher-val'))
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--log-dir', type=Path, default=OUTPUT)
    p.add_argument('--scenes', nargs='+')
    p.add_argument('--frame-limit', type=int)
    p.add_argument('--frame-batch', type=int, default=1)
    p.add_argument('--semantic-points', type=int, help='Reproduce a capped cache in a separate pilot only.')
    p.add_argument('--odise-cache', type=Path, help='Use independently generated ODISE masks in a separate pilot.')
    p.add_argument('--wait-assets', action='store_true')
    p.add_argument('--teacher-predictions', action='store_true')
    p.add_argument('--banks', type=Path, default=OUTPUT / 'eval-text-banks.npz')
    args = p.parse_args()
    if args.frame_batch < 1:
        p.error('--frame-batch must be positive')
    if args.frame_limit and not args.scenes:
        p.error('a frame limit requires an explicit pilot scene set')
    if args.frame_limit and args.root.resolve() == ROOT.resolve():
        p.error('a frame-limited pilot needs a separate root')
    if args.semantic_points is not None and (args.semantic_points <= 0 or not args.scenes
                                              or args.root.resolve() == ROOT.resolve()):
        p.error('a semantic cap requires a positive size, explicit pilot scenes and a separate root')
    if args.odise_cache is not None and (args.split!='train' or not args.scenes or args.root.resolve()==ROOT.resolve()):
        p.error('an alternate ODISE cache requires explicit train pilot scenes and a separate root')
    dataset_split = 'val' if args.split == 'teacher-val' else args.split
    score_teacher = args.teacher_predictions or args.split == 'teacher-val'
    if args.split == 'val' and score_teacher:
        p.error('use teacher-val to run the V1 teacher on validation')
    allowed = split_lists()[dataset_split]
    selection = args.scenes or allowed
    if not set(selection) <= set(allowed):
        p.error('requested scene is outside the selected official split')
    torch.set_num_threads(2)
    names = sorted(selection)
    pilot = set((PILOT / 'train-scenes.txt').read_text().split())
    names.sort(key=lambda n: (n not in pilot, n))
    def finished(scene):
        product = (args.root / dataset_split / f'{scene}.npz').is_file()
        if score_teacher:
            prediction = (args.root / 'teacher-predictions' / dataset_split / f'{scene}.npz').is_file()
            return product and prediction
        return product
    missing = {n for n in names if not finished(n)}
    if args.split != 'val' and missing:
        from export_dense import load_frozen_model
        from export_odise_cached_maskclip import visual_encoder
        net, transform = load_frozen_model()
        encoder = visual_encoder(Path('weights').resolve())
        thermal = ThermalGuard()
        banks = load_banks(args.banks, 'cuda') if score_teacher else None
    elif args.split == 'val':
        mapping = gt_mapping()
    log_path = args.log_dir / f'prepare-{args.split}.jsonl'
    args.log_dir.mkdir(parents=True, exist_ok=True)
    failures = {}
    idle_since = time.monotonic()
    with log_path.open('a', buffering=1) as log:
        while missing:
            pending = [s for s in names if s in missing and ready(args.root, args.split, s)]
            if not pending:
                if not args.wait_assets or time.monotonic() - idle_since > 1800:
                    break
                time.sleep(15)
                continue
            idle_since = time.monotonic()
            for scene in pending:
                missing.remove(scene)
                try:
                    if args.split == 'val':
                        info = prepare_val(scene, args.root, mapping)
                    else:
                        old_target = (args.root / 'train' / f'{scene}.npz').is_file()
                        if dataset_split == 'train' and old_target and score_teacher:
                            info = replay_teacher(scene, args.root, args.frame_limit, net, transform,
                                                  thermal, banks, args.frame_batch)
                        else:
                            info = prepare_train(scene, args.root, args.frame_limit, net, transform,
                                                 encoder, thermal, args.semantic_points, banks, dataset_split,
                                                 args.frame_batch, odise_cache=args.odise_cache)
                        info.update(thermal.summary())
                        info['cuda_cache_released_mib'] = release_idle_cuda_memory()
                except (ValueError, OSError, RuntimeError) as exc:
                    failures[scene] = str(exc)
                    info = dict(error=str(exc))
                    if args.split != 'val':
                        gc.collect()
                        torch.cuda.empty_cache()
                row = dict(scene=scene, remaining=len(missing), **info)
                line = json.dumps(row)
                print(line, flush=True)
                log.write(line + '\n')
    manifest = dict(split=args.split, requested=selection, frame_limit=args.frame_limit,
                    semantic_point_limit=args.semantic_points,
                    missing=sorted(missing), failures=failures)
    if args.odise_cache is not None:
        manifest['odise_cache']=str(args.odise_cache.resolve())
    save_json(args.log_dir / f'prepare-{args.split}-status.json', manifest)
    if missing or failures:
        raise SystemExit(f'{len(missing)} scenes missing assets and {len(failures)} failed validation')


if __name__ == '__main__':
    main()
