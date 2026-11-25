"""RegPix3D pipeline helpers from sonata backbone."""

import point_transformer_v3 as ptv3

from point_transformer_v3.presets import SONATA_WEIGHTS

from point_transformer_v3.weights import sha256_of

import torch

def load_backbone(weights, precision):
    if not torch.cuda.is_available():
        raise RuntimeError('Sonata training requires a CUDA-capable GPU')
    if weights is not None and sha256_of(weights) != SONATA_WEIGHTS.sha256:
        raise ValueError('Backbone weights differ from the published Sonata preset')
    return ptv3.load('sonata', weights=weights, device='cuda', precision=precision, warmup=False)
