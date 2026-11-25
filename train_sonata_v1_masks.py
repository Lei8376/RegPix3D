"""RegPix3D pipeline helpers from train sonata v1 masks."""

from project_paths import SONATA_HOME

import gc

import numpy as np

import point_transformer_v3 as ptv3

import torch

SONATA = SONATA_HOME

from sonata_backbone import load_backbone

MIB = 2 ** 20

GRID = .02

def load_scene(path, train):
    required = ('coord', 'color', 'normal') + (('owner', 'soft', 'known', 'uncertain',
                'pixel_idx', 'pixel', 'group_clip', 'group_native') if train else ('truth20', 'truth200'))
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in required}
        if not train and 'coord200' in f.files:
            data.update({k+'200': f[k+'200'] for k in ('coord', 'color', 'normal')})
    n = len(data['coord'])
    if any(data[k].shape != (n, 3) or not np.isfinite(data[k]).all()
           for k in ('coord', 'color', 'normal')):
        raise ValueError(f'{path}: invalid XYZ/RGB/normal point order')
    if not train:
        count200 = len(data.get('coord200', data['coord']))
        if data['truth20'].shape != (n,) or data['truth200'].shape != (count200,):
            raise ValueError(f'{path}: evaluation labels do not align to their point clouds')
    if train:
        data['valid_mask'] = data['known'] & ~data['uncertain'] & (data['owner'] >= 0)
        active = data['owner'][data['valid_mask']]
        if (not len(active) or int(active.max()) >= len(data['group_clip'])
                or len(data['group_clip']) != len(data['group_native'])
                or data['pixel'].shape != (len(data['pixel_idx']), 512)
                or not np.all((data['soft'] >= 0) & (data['soft'] <= 1))):
            raise ValueError(f'{path}: invalid V1 mask or visual target')
        data['pixel_order'] = np.full(n, -1, np.int32)
        data['pixel_order'][data['pixel_idx']] = np.arange(len(data['pixel_idx']))
    return data

def tensor(array):
    return torch.as_tensor(array, device='cuda')

def partition(ids, xyz):
    axis = int(np.ptp(xyz[ids], axis=0).argmax())
    mid = len(ids) // 2
    order = np.argpartition(xyz[ids, axis], mid)
    return ids[order[:mid]], ids[order[mid:]]

def point_input(data, ids):
    return ptv3.prepare(*(data[k][ids] for k in ('coord', 'color', 'normal')),
                        preset='sonata', device='cuda', grid_size=GRID)

class AdaptiveBudget:
    def __init__(self, starting_voxels):
        self.limit = starting_voxels
        self.stable = 0
        self.ooms = 0

    def oom(self, observed):
        self.ooms += 1
        self.stable = 0
        self.limit = max(2048, int(min(self.limit, observed) * .70))

    def update(self, observed, peak, split_for_memory):
        free, _ = torch.cuda.mem_get_info()
        usable_mib = max(1, (free + torch.cuda.memory_reserved()) / MIB - 768)
        if peak > .96 * usable_mib:
            self.limit = max(2048, min(self.limit, int(.90 * observed)))
            self.stable = 0
        elif (split_for_memory or observed >= .7 * self.limit) and peak < .86 * usable_mib:
            self.stable += 1
            if self.stable >= 8:
                self.limit = min(650000, int(1.15 * self.limit))
                self.stable = 0

def cleanup():
    gc.collect()
    torch.cuda.empty_cache()

def is_cuda_oom(error):
    return (isinstance(error, torch.cuda.OutOfMemoryError) or
            isinstance(error, torch.AcceleratorError) and 'out of memory' in str(error).lower())

def counts(predicted, truth, n):
    valid = truth >= 0
    y, g = truth[valid], predicted[valid]
    correct = y[y == g]
    return np.stack([np.bincount(p, minlength=n) for p in (y, g, correct)])

def metrics(values, selected):
    gt, pred, tp = values
    supported = (gt > 0) & selected
    valid = int(supported.sum())
    return dict(mIoU=float(100 * (tp[supported] / (gt + pred - tp)[supported]).mean()) if valid else None,
                mAcc=float(100 * (tp[supported] / gt[supported]).mean()) if valid else None,
                gt_classes=valid, gt_points=int(gt[selected].sum()))
