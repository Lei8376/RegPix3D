from project_paths import LSEG_REPO, SCANNET_ROOT

import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import torchvision.transforms as T

REPO = LSEG_REPO
DATA = (SCANNET_ROOT / 'scannet_2d')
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


def dense_frame(net, transform, image, letterbox, side):
    if letterbox:
        resized = ImageOps.contain(image, (side, side), Image.Resampling.BILINEAR)
        left, top = (side - resized.width) // 2, (side - resized.height) // 2
        right, bottom = left + resized.width, top + resized.height
        if any(x % 2 for x in (left, top, right, bottom)):
            raise ValueError('Letterbox boundaries must align to the half-resolution feature grid')
        canvas = Image.new('RGB', (side, side), (128, 128, 128))
        canvas.paste(resized, (left, top))
    else:
        left, top, right, bottom = 0, 0, side, side
        canvas = image.resize((side, side), Image.Resampling.BILINEAR)
    grid = dense_grids(net, transform(canvas).unsqueeze(0), side)
    array = grid[0, top//2:bottom//2, left//2:right//2].contiguous().cpu().numpy()
    return array, [left,top,right,bottom]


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--projection-summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--letterbox', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    net, transform = load_frozen_model()
    rows = []
    for scene, payload in json.loads(args.projection_summary.read_text())['scenes'].items():
        for row in payload['frames']:
            frame = row['frame']
            image = Image.open(DATA/scene/'color'/f'{frame}.jpg').convert('RGB')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for retry, side in enumerate((480, 384, 288)):
                try:
                    array, crop = dense_frame(net, transform, image, args.letterbox, side)
                except torch.cuda.OutOfMemoryError:
                    if side == 288:
                        raise
                    print(f'CUDA OOM for {scene}/{frame} at {side}; retry smaller',flush=True)
                else:
                    break
                torch.cuda.empty_cache()
            torch.cuda.synchronize()
            metrics = dict(scene=scene, frame=frame, shape=array.shape, seconds=time.monotonic()-start,
                           letterbox=args.letterbox, crop_xyxy=crop, side=side, oom_retries=retry,
                           allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            np.save(args.out/f'{scene}_{frame}_lseg.npy',array)
            rows.append(metrics)
            print(json.dumps(metrics),flush=True)
    (args.out/'summary.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
