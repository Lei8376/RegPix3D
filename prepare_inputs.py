"""Prepare point clouds, validation labels, and the RegPix3D semantic adapter."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from project_paths import ASSET_ROOT, V3_ROOT
from sonata_full_data import save_npz, split_lists


def prepare_geometry(scene, geometry):
    from build_sonata_v1_data import RAW, load_mesh, normal_vectors, packed, transfer

    target = geometry / 'train' / f'{scene}.npz'
    if target.is_file():
        return
    folder = geometry / 'assets/train' / scene
    raw = RAW / scene / f'{scene}_vh_clean_2.labels.ply'
    standalone = folder / f'{scene}_vh_clean_2.ply'
    source = raw if raw.is_file() else standalone
    xyz, color, triangles = load_mesh(source)
    try:
        cloud, _ = packed('train', scene, xyz, triangles)
    except ValueError:
        if source != standalone:
            if not standalone.is_file():
                transfer(scene, standalone.name, standalone)
            xyz, color, triangles = load_mesh(standalone)
        cloud = dict(coord=xyz, color=color.astype(np.float32), normal=normal_vectors(xyz, triangles))
    save_npz(target, compressed=True, **cloud)


def prepare_validation_scene(scene, geometry, out, mapping):
    from build_sonata_v1_data import prepare_val

    destination = out / 'validation' / f'{scene}.npz'
    if not destination.is_file():
        prepare_val(scene, geometry, mapping, destination=destination)


def prepare_calibration(out):
    import torch

    from compare_v2_semantic_spaces import build_banks
    from evaluate_f3d_semantic_visibility import JointCalibration

    root = out / 'inputs'
    with np.load(root / 'eval-text-banks.npz', allow_pickle=False) as archive:
        names = archive['names20'].tolist() + archive['names200'].tolist()
        queries = tuple(np.concatenate((archive[f'{kind}20'], archive[f'{kind}200']))
                        for kind in ('pixel', 'clip', 'native'))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with torch.inference_mode():
        _, anchors, _ = build_banks(names, list(dict.fromkeys(names)))
        JointCalibration(root / 'joint-projection.npz', queries, anchors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('geometry', 'validation', 'calibration'))
    parser.add_argument('--out', type=Path, default=V3_ROOT)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.stage == 'calibration':
        if args.scenes:
            parser.error('Calibration uses the fixed text banks')
        prepare_calibration(args.out)
        return
    official = split_lists()['val' if args.stage == 'validation' else 'train']
    scenes = args.scenes or official
    if len(set(scenes)) != len(scenes) or not set(scenes) <= set(official):
        parser.error('Scenes must be unique and belong to the requested official split')
    geometry = args.out / 'geometry'
    geometry.mkdir(parents=True, exist_ok=True)
    assets = geometry / 'assets'
    if not assets.exists():
        source_assets = ASSET_ROOT / 'assets'
        if not source_assets.is_dir():
            raise FileNotFoundError(f'Prepare ScanNet assets at {source_assets}')
        assets.symlink_to(source_assets, target_is_directory=True)
    if args.stage == 'geometry':
        work = partial(prepare_geometry, geometry=geometry)
    else:
        from build_sonata_v1_data import gt_mapping
        work = partial(prepare_validation_scene, geometry=geometry, out=args.out, mapping=gt_mapping())
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for count, _ in enumerate(executor.map(work, scenes), 1):
            if count == 1 or count % 50 == 0 or count == len(scenes):
                print(f'{args.stage} {count}/{len(scenes)}', flush=True)


if __name__ == '__main__':
    main()
