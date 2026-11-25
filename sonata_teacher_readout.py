"""RegPix3D pipeline helpers from sonata teacher readout."""

from project_paths import LABEL_TABLE

import csv

from pathlib import Path

import runpy

import numpy as np

import torch

from sonata_full_data import DATASET

CONSTANTS = Path('scene-miou-results/scannet200_constants.py')

TSV = LABEL_TABLE

NYU20 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39)

def label_maps():
    ids = runpy.run_path(str(CONSTANTS))['VALID_CLASS_IDS_200']
    n40 = {v: i for i, v in enumerate(NYU20)}
    fine_index = {v: i for i, v in enumerate(ids)}
    coarse, fine = {}, {}
    with TSV.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            name = row['raw_category']
            coarse.setdefault(name, n40.get(int(row['nyu40id']), -1))
            fine.setdefault(name, fine_index.get(int(row['id']), -1))
    return coarse, fine

def train_ground_truth(scene, root, maps):
    from build_sonata_v1_data import val_labels

    target = root / 'train' / f'{scene}.npz'
    with np.load(target, allow_pickle=False) as f:
        coord = f['coord']
    source = DATASET / 'scannet_3d' / 'train' / f'{scene}_vh_clean_2.pth'
    packed_xyz, _, packed_labels = torch.load(source, map_location='cpu', weights_only=False)
    directory = root / 'assets' / 'train-eval' / scene
    fine = val_labels(scene, directory, maps[1])
    if len(fine) != len(coord):
        raise ValueError(f'{scene}: official ScanNet200 annotations differ in vertex count from the target')
    if np.array_equal(coord, packed_xyz):
        coarse = np.where((packed_labels >= 0) & (packed_labels < 20), packed_labels, -1).astype(np.int16)
        provenance = 'packed-ScanNet20'
    else:
        # Alternate targets are generated from the corresponding official v2 mesh.
        coarse = val_labels(scene, directory, maps[0])
        provenance = 'v2-aggregation-on-alternate-mesh'
    return {'20': coarse, '200': fine}, provenance

def confusion(pred, truth, n):
    if pred.shape != truth.shape:
        raise ValueError(f'Prediction and ground truth vertex count differ: {len(pred)} != {len(truth)}')
    valid = truth >= 0
    y, g = truth[valid], pred[valid]
    have = g >= 0
    correct = y[y == g]
    return (np.bincount(y, minlength=n), np.bincount(g[have], minlength=n),
            np.bincount(correct, minlength=n), np.bincount(y[have], minlength=n))

def metrics(rows, filter_by):
    gt, predicted, tp, covered = rows
    supported = filter_by & (gt > 0)
    total = int(gt[filter_by].sum())
    return dict(mIoU=float(100 * (tp[supported] / (gt + predicted - tp)[supported]).mean()) if total else None,
                mAcc=float(100 * (tp[supported] / gt[supported]).mean()) if total else None,
                gt_classes=int(supported.sum()), gt_points=total,
                coverage=float(100 * covered[filter_by].sum() / total) if total else None)
