"""Confidence-weighted distillation and same-point RGB consistency."""

import numpy as np
import torch
from torch.nn.functional import normalize

from train_sonata_v1_masks import point_input, tensor


LOW_CONFIDENCE, HIGH_CONFIDENCE = .38, .65
MINIMUM_DISTILLATION = .35
CONSISTENCY_STRENGTH = .25
RGB_GAIN_RANGE = (.85, 1.15)
RGB_BIAS_RANGE = (-12., 12.)


def reliability_weights(equal, confidence, propagated):
    reliability = np.clip((confidence - LOW_CONFIDENCE) / (HIGH_CONFIDENCE - LOW_CONFIDENCE), 0., 1.)
    uncertainty = 1. - reliability
    distillation = equal * (1. - (1. - MINIMUM_DISTILLATION) * uncertainty)
    for group in (propagated, ~propagated):
        if group.any():
            distillation[group] *= equal[group].sum(dtype=np.float64) / distillation[group].sum(dtype=np.float64)
    return distillation, CONSISTENCY_STRENGTH * equal * uncertainty


def perturb_rgb(color, seed):
    rng = np.random.default_rng(seed)
    gain = rng.uniform(*RGB_GAIN_RANGE, 3).astype(np.float32)
    bias = rng.uniform(*RGB_BIAS_RANGE, 3).astype(np.float32)
    return np.clip(color * gain + bias, 0., 255.)


def backward_rgb_consistency(model, inverse, voxels, restored, data, ids, rows, reference, scale):
    consistency = data['consistency_weight'][rows]
    selected = consistency > 0
    if not selected.any():
        return 0.
    active = tensor(selected)
    reference = reference[active]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        augmented, augmented_inverse = point_input(dict(data, color=data['perturbed_color']), ids)
        if not torch.equal(augmented_inverse, inverse):
            raise RuntimeError('RGB perturbations must preserve the original voxel map')
        prediction = normalize(model.project(model.encode(augmented)[voxels]), dim=1)[restored[active]]
        loss = scale * ((1. - (prediction * reference).sum(1)) * tensor(consistency[selected])).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite consistency loss')
        loss.backward()
    return float(loss.detach())
