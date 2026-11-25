"""RegPix3D pipeline helpers from evaluate v2 fused targets."""

import torch

def gpu(value):
    return torch.as_tensor(value, device='cuda')

def score_whiten(value, cov):
    return value / ((value @ cov * value).sum(1).clamp_min(.0001).sqrt()[:, None])

def standardize(value):
    return (value-value.mean(1,keepdim=True))/value.std(1,correction=0,keepdim=True).clamp_min(.01)
