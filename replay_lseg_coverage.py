"""Compare view coverage and ScanNet readouts without generating new teacher targets."""

import argparse
import json
from pathlib import Path
import time

import clip
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from audit_scheme_a_semantics import next_counts
from evaluate import NYU20, labels_for_scene
from evaluate_scene_fusion import DEFAULT_TSV, load_vocabulary
from export_dense import DATA, dense_frame, load_frozen_model
from measure_projected_mask_disagreement import NYU20_NAMES


ARMS = ('selected_5cm', 'all_5cm', 'all_relative')


def project_both(xyz, pose, depth, depth_intrinsic, rgb_intrinsic, *, with_error=False):
    width, height = depth.shape[::-1]
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    vertices = np.flatnonzero(camera[:, 2] > 0)
    points = camera[vertices]
    z = points[:, 2]
    uv_depth = (points @ depth_intrinsic.T)[:, :2] / z[:, None]
    uv_rgb = (points @ rgb_intrinsic.T)[:, :2] / z[:, None]
    edge = np.array([width - 1, height - 1])
    inside = ((uv_depth >= 0) & (uv_depth <= edge) &
              (uv_rgb >= 0) & (uv_rgb <= edge)).all(axis=1)
    vertices, uv_rgb, uv_depth, z = [x[inside] for x in (vertices, uv_rgb, uv_depth, z)]
    ud, vd = np.rint(uv_depth).astype(np.int32).T
    measured = depth[vd, ud]
    error = np.abs(measured - z)
    strict = (measured > 0) & (error <= .05)
    rgb_pixel = np.rint(uv_rgb)
    inset = ((rgb_pixel >= 10) & (rgb_pixel <= edge - 10)).all(axis=1)
    relative = (measured > 0) & (error <= .25 * measured) & inset
    keep = strict | relative
    projection = vertices[keep], uv_rgb[keep], strict[keep], relative[keep]
    return (*projection, error[keep]) if with_error else projection


def extract_grid(net, transform, path):
    with Image.open(path) as image:
        image = image.convert('RGB')
    for side in (480, 384, 288):
        try:
            grid, _ = dense_frame(net, transform, image, False, side)
        except torch.cuda.OutOfMemoryError:
            if side == 288:
                raise
            print(f'{path} OOM at {side}; reducing resolution', flush=True)
        else:
            return grid, side
        torch.cuda.empty_cache()


def sample_features(grid, coords, width, height):
    image = torch.from_numpy(np.array(grid)).cuda().float().permute(2, 0, 1)[None]
    uv = torch.from_numpy(coords.astype(np.float32)).cuda()
    uv = 2 * (uv + .5) / uv.new_tensor([width, height]) - 1
    vectors = F.grid_sample(image, uv[None, None], padding_mode='border', align_corners=False)
    return F.normalize(vectors[0, :, 0].T, dim=1)


def get_scores(grid, coords, width, height, text_bank):
    return sample_features(grid, coords, width, height) @ text_bank.T


def metrics(full, visible):
    tp = full[:, :-1].diagonal().astype(float)
    actual = full.sum(axis=1)
    pred = full[:, :-1].sum(axis=0)
    covered = visible.sum(axis=1)
    valid = actual > 0

    def ratio(numerator, denom):
        return np.divide(numerator, denom, out=np.zeros_like(tp), where=denom > 0)

    result = dict(coverage=float(covered.sum() / actual.sum()),
                  gt_vertices=int(actual.sum()), covered_gt_vertices=int(covered.sum()),
                  gt_classes=int(valid.sum()),
                  miou=float(ratio(tp, actual + pred - tp)[valid].mean()),
                  macc=float(ratio(tp, actual)[valid].mean()),
                  miou_visible=float(ratio(tp, covered + pred - tp)[covered > 0].mean()))
    if len(actual) == 20:
        result['miou_openscene_style'] = float(ratio(tp, covered + pred - tp).mean())
        result['macc_openscene_style'] = float(ratio(tp, actual).mean())
    return result


def run_scene(scene, info, net, transform, bank, vocabulary, args):
    started = time.monotonic()
    root = DATA / scene
    with np.load(args.geometry / f'{scene}_geometry.npz') as geom:
        xyz = geom['xyz']
    gt, instance_names, _ = labels_for_scene(args.mesh, scene, xyz)
    names, _, category_ids = vocabulary
    classes = len(names)
    if category_ids is None:
        truth = np.full(len(xyz), -1, np.int16)
        for i, label in enumerate(NYU20):
            truth[gt['semantic20'] == label] = i
    else:
        instances = np.full(max(instance_names) + 2, -1, np.int32)
        for i, name in instance_names.items():
            instances[i + 1] = category_ids[name]
        truth = instances[gt['instance'] + 1]
    chosen = {str(frame['frame']) for frame in info['frames']}
    cal = info['calibration']
    dk, rk = [np.asarray(cal[key])[:3, :3] for key in ('depth_intrinsic', 'rgb_intrinsic')]
    scores = {key: torch.zeros((len(xyz), bank.shape[0]), device='cuda') for key in ARMS}
    counts = {key: np.zeros(len(xyz), np.uint16) for key in ARMS}
    used = set()
    frames, inferred, reduced = 0, 0, 0
    for path in sorted((root / 'color').glob('*.jpg'), key=lambda p: int(p.stem)):
        frame = path.stem
        depth_path, pose_path = root / 'depth' / f'{frame}.png', root / 'pose' / f'{frame}.txt'
        if not depth_path.exists() or not pose_path.exists():
            continue
        pose = np.loadtxt(pose_path)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)):
            continue
        with Image.open(depth_path) as image:
            depth = np.asarray(image, dtype=np.float64) / cal['depth_shift']
        vertices, coords, strict, relative = project_both(xyz, pose, depth, dk, rk)
        if frame in chosen:
            with np.load(args.projection / f'{scene}_{frame}_projection.npz') as saved:
                if not (np.array_equal(vertices[strict], saved['vertex_id']) and
                        np.allclose(coords[strict], saved['uv'], atol=1e-4, rtol=0)):
                    raise ValueError(f'Replayed projection differs from saved {scene}/{frame}')
            used.add(frame)
        if not len(vertices):
            continue
        cached = args.lseg / f'{scene}_{frame}_lseg.npy'
        if cached.exists():
            grid = np.load(cached, allow_pickle=False)
        else:
            grid, side = extract_grid(net, transform, path)
            inferred += 1
            reduced += side != 480
        logits = get_scores(grid, coords, depth.shape[1], depth.shape[0], bank)
        cases = [('all_5cm', strict), ('all_relative', relative)]
        if frame in chosen:
            cases.append(('selected_5cm', strict))
        for key, mask in cases:
            ids = vertices[mask]
            counts[key][ids] += 1
            scores[key].index_add_(0, torch.from_numpy(ids).cuda(), logits[torch.from_numpy(mask).cuda()])
        frames += 1
    if used != chosen:
        raise ValueError(f'Missing previously selected frames in {scene}: {chosen - used}')
    cubes = {}
    for key, score in scores.items():
        has_prediction = counts[key] > 0
        for prompt, logits in zip(('bare', 'prompt'), score.chunk(2, dim=1)):
            label = logits.argmax(dim=1).cpu().numpy()
            label[~has_prediction] = -1
            cubes[f'{key}/{prompt}'] = np.stack((next_counts(truth, label, classes),
                                     next_counts(truth[has_prediction], label[has_prediction], classes)))
    stats = dict(scene=scene, selected_frames=len(used), frames=frames, inferred=inferred,
                 reduced_resolution_frames=reduced, seconds=time.monotonic() - started)
    print(json.dumps(dict(**stats, results={k: metrics(*v) for k, v in cubes.items()})), flush=True)
    return stats, cubes


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--projection', type=Path, default=Path('views24-projection'))
    p.add_argument('--geometry', type=Path, default=Path('views24-grow'))
    p.add_argument('--lseg', type=Path, default=Path('views24-lseg'))
    p.add_argument('--mesh', type=Path, default=Path('mesh'))
    p.add_argument('--vocabulary', choices=('20', '200'), default='20')
    p.add_argument('--constants', type=Path, default=Path('scene-miou-results/scannet200_constants.py'))
    p.add_argument('--scene', nargs='+')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.monotonic()
    scenes = json.loads((args.projection / 'summary.json').read_text())['scenes']
    vocabulary = ((tuple(NYU20_NAMES.values()), None, None) if args.vocabulary == '20'
                  else load_vocabulary(args.constants, DEFAULT_TSV)['200'])
    names = tuple(vocabulary[0])
    prompts = tuple(f'a {name} in a scene' for name in names)
    if args.vocabulary == '20':
        prompts = prompts[:-1] + ('other',)
    model, _ = clip.load('ViT-B/32', device='cuda', jit=False)
    tokens = clip.tokenize(names + prompts).cuda()
    text_bank = F.normalize(torch.cat([model.encode_text(t).float() for t in tokens.split(64)]), dim=1)
    del model
    torch.cuda.empty_cache()
    net, transform = load_frozen_model()
    torch.cuda.reset_peak_memory_stats()
    pooled, rows = {}, []
    for scene in args.scene or scenes:
        row, matrices = run_scene(scene, scenes[scene], net, transform, text_bank, vocabulary, args)
        rows.append(row)
        np.savez_compressed(args.out / f'{scene}.npz', **matrices)
        for key, pair in matrices.items():
            pooled.setdefault(key, np.zeros_like(pair))[:] += pair
        result = dict(vocabulary=args.vocabulary, scenes=rows, pooled={k: metrics(*v) for k, v in pooled.items()},
                      total_seconds=time.monotonic()-start, device=torch.cuda.get_device_name(),
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        (args.out / 'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
