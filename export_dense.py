"""RegPix3D pipeline helpers from export dense."""

from project_paths import LSEG_REPO

import sys

from unittest.mock import patch

import torch

import torch.nn.functional as F

import torchvision.transforms as T

REPO = LSEG_REPO

sys.path.insert(0, str(REPO))

from modules.models.lseg_net import LSegNet, forward_vit

from modules.models import lseg_vit

@torch.inference_mode()
def dense_grids(net, images, side, verify=True):
    """Produce the same FP16 HWC grids used by the exporter, without a host copy."""
    net.pretrained.model.patch_embed.img_size = (side, side)
    with torch.autocast('cuda', dtype=torch.float16):
        layers = forward_vit(net.pretrained, images.cuda())
        levels = [getattr(net.scratch, f'layer{i}_rn')(x) for i, x in enumerate(layers, 1)]
        x = net.scratch.refinenet4(levels[-1])
        for i in (3, 2, 1):
            x = getattr(net.scratch, f'refinenet{i}')(x, levels[i-1])
        feat = F.normalize(net.scratch.head1(x).float(), dim=1)
        if verify and not torch.isfinite(feat).all():
            raise ValueError('Nonfinite image feature')
        return feat.permute(0, 2, 3, 1).half().contiguous()

def load_frozen_model():
    checkpoint = torch.load(REPO/'checkpoints/demo_e200.ckpt', map_location='cpu',
                            mmap=True, weights_only=False)
    state = {k.removeprefix('net.'): v for k,v in checkpoint['state_dict'].items()
             if k.startswith(('net.pretrained.', 'net.scratch.'))}
    create = lseg_vit.timm.create_model
    # The checkpoint supplies the image weights. The text branch is never built or called.
    with patch.object(lseg_vit.clip, 'load', return_value=(None, None)), \
         patch.object(lseg_vit.clip, 'tokenize', return_value=None), \
         patch.object(lseg_vit.timm, 'create_model',
                      side_effect=lambda name, **kw: create(name, pretrained=False)):
        net = LSegNet(labels=[], crop_size=480, features=256, arch_option=0,
                      backbone='clip_vitl16_384', block_depth=0, activation='lrelu')
    expected = {k for k in net.state_dict() if k.startswith(('pretrained.', 'scratch.'))}
    if expected - state.keys():
        raise RuntimeError(f'Missing image keys: {sorted(expected - state.keys())[:30]}')
    net.load_state_dict(state, strict=False)
    del checkpoint, state
    net.pretrained.model.patch_embed.img_size = (480, 480)
    net.eval().cuda()
    transform = T.Compose([T.ToTensor(), T.Normalize([.5]*3,[.5]*3)])
    return net, transform
