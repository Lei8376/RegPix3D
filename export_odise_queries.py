"""Export matched pre-classification ODISE caption queries on the locked pilot frames."""

from project_paths import SCANNET_ROOT

import argparse
from collections import OrderedDict
from contextlib import nullcontext
import gc
import json
import logging
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def build_model(source, weights):
    import open_clip
    from detectron2.config import LazyConfig
    from ldm.util import instantiate_from_config
    from odise.config import instantiate_odise
    from odise.modeling.meta_arch import ldm
    from omegaconf import OmegaConf
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    tokenizer_dir = weights / 'clip-tokenizer'
    clip_factory = open_clip.create_model_and_transforms
    tokenizer_factory = CLIPTokenizer.from_pretrained

    def local_clip(*args, **kwargs):
        return clip_factory(*args, cache_dir=str(weights), **kwargs)

    def local_latent_config(config_name):
        cfg = OmegaConf.load(weights / config_name)
        return instantiate_from_config(cfg.model)

    def load_sd(model):
        path = weights / 'sd-v1-3.ckpt'
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)['state_dict']
        incompatible = model.ldm.load_state_dict(state, strict=False)
        relevant = ('model.diffusion_model.', 'first_stage_model.', 'cond_stage_model.transformer.')
        missing = [key for key in incompatible.missing_keys if key.startswith(relevant)
                   and not key.endswith('.position_ids')]
        if missing:
            raise RuntimeError(f'Stable Diffusion image or conditioning weights missing: {missing[:20]}')
        print(f'Stable Diffusion backbone loaded from {path}', flush=True)

    cfg = LazyConfig.load(str(source / 'configs/common/models/odise_with_caption.py'))
    cfg.model.word_head = None
    cfg.model.clip_head = None
    cfg.model.criterion = None
    cfg.model.grounding_criterion = None
    cfg.model.backbone.use_checkpoint = False
    torch.manual_seed(42)
    start = time.monotonic()
    with patch.object(open_clip, 'create_model_and_transforms', side_effect=local_clip), \
         patch.object(ldm, 'build_ldm_from_cfg', side_effect=local_latent_config), \
         patch.object(ldm.LatentDiffusion, 'load_pretrain', load_sd), \
         patch.object(CLIPTokenizer, 'from_pretrained', side_effect=lambda _: tokenizer_factory(tokenizer_dir)), \
         patch.object(CLIPTextModel, 'from_pretrained',
                      side_effect=lambda _: CLIPTextModel(CLIPTextConfig.from_pretrained(tokenizer_dir))):
        model = instantiate_odise(cfg.model)
    payload = torch.load(weights / 'odise-caption.pth', map_location='cpu', weights_only=False)
    saved = payload['model']
    state = OrderedDict((key, value) for key, value in saved.items()
                        if key.startswith(('backbone.', 'sem_seg_head.')))
    state._metadata = saved._metadata
    incompatible = model.load_state_dict(state, strict=False)
    ignored = set(model.ignored_state_dict())
    missing = sorted(key for key in incompatible.missing_keys
                     if key.startswith(('backbone.', 'sem_seg_head.'))
                     and key not in ignored and not key.endswith('.position_ids'))
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(f'ODISE checkpoint mismatch. Missing {missing[:20]}. '
                           f'Unexpected {incompatible.unexpected_keys[:20]}')
    print(f'Loaded caption checkpoint and frozen image backbones in {time.monotonic()-start:.2f}s', flush=True)
    return model.eval()


def export_frame(model, image, device, target_short, precision, nn_resize, with_objectness=False):
    from detectron2.structures import ImageList

    h, w = image.shape[:2]
    width = int(w * target_short / min(w, h) + .5)
    height = int(h * target_short / min(w, h) + .5)
    resized = np.asarray(Image.fromarray(image).resize((width, height), nn_resize)).copy()
    tensor = torch.from_numpy(resized).permute(2, 0, 1).contiguous().to(device, torch.float32)
    amp = torch.autocast('cuda', dtype=precision) if device == 'cuda' else nullcontext()
    with torch.inference_mode(), amp:
        inputs = (tensor - model.pixel_mean) / model.pixel_std
        batch = ImageList.from_tensors([inputs], model.size_divisibility)
        outputs = model.sem_seg_head(model.backbone(batch.tensor))
        query_embeddings = outputs['mask_embed'][0].float()
        query_logits = outputs['pred_masks'].float()
        # Same padded-image interpolation and unpadded crop as ODISE, one query slice at a time.
        masks = []
        for chunk in query_logits.split(8, dim=1):
            chunk = F.interpolate(chunk, size=batch.tensor.shape[-2:],
                                  mode='bilinear', align_corners=False)[..., :height, :width]
            chunk = F.interpolate(chunk, size=(h, w), mode='bilinear', align_corners=False)
            masks.append(chunk[0].cpu())
        query_logits = torch.cat(masks)
        if query_logits.shape != (100, h, w) or query_embeddings.shape != (100, 256):
            raise ValueError(f'Unexpected query shapes {query_logits.shape}, {query_embeddings.shape}')
        if not torch.isfinite(query_logits).all() or not torch.isfinite(query_embeddings).all():
            raise FloatingPointError('Nonfinite ODISE decoder output')
        result = (query_logits.half().numpy(), query_embeddings.half().cpu().numpy(),
                  [width, height], list(batch.tensor.shape[-2:][::-1]))
        if not with_objectness:
            return result
        binary = outputs['pred_logits'][0].float()
        if binary.shape != (len(query_logits), 2) or not torch.isfinite(binary).all():
            raise FloatingPointError('Unexpected binary ODISE objectness output')
        return (*result, binary.softmax(dim=-1)[:, 0].cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--projection-summary', type=Path)
    selection.add_argument('--scan-splits', nargs='+', choices=('train', 'val'),
                           help='Process every available registered RGB-D frame in these ScanNet splits')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=(SCANNET_ROOT/'scannet_2d'))
    parser.add_argument('--short-edge', type=int, default=1024)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--fixed-resolution', action='store_true',
                        help='Keep the declared short edge on CUDA memory pressure.')
    parser.add_argument('--with-objectness', action='store_true',
                        help='Also save class-agnostic foreground probabilities for the raw queries')
    parser.add_argument('--binary-cache', action='store_true',
                        help='Write a separate cache of nonempty 0-logit masks for the V3 exporter')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    start = time.monotonic()
    model = build_model(args.source.resolve(), args.weights.resolve())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    if args.projection_summary is not None:
        pixels = json.loads(args.projection_summary.read_text())['scenes']
        jobs = [(scene, row['frame']) for scene, payload in pixels.items() for row in payload['frames']]
    else:
        from sonata_full_data import split_lists

        splits = split_lists()
        jobs = []
        for split in dict.fromkeys(args.scan_splits):
            for scene in splits[split]:
                folder = args.data/scene
                for rgb in sorted((folder/'color').glob('*.jpg'), key=lambda path: int(path.stem)):
                    frame = rgb.stem
                    if (folder/'depth'/f'{frame}.png').is_file() and (folder/'pose'/f'{frame}.txt').is_file():
                        jobs.append((scene, frame))
    if not jobs:
        raise ValueError('No registered RGB-D frames found')
    jobs = jobs[:args.limit]
    shortest = args.short_edge
    precision = torch.float16
    rows = []
    for scene, frame in jobs:
        target = (args.out/scene/f'{frame}_odise.npz' if args.binary_cache else
                  args.out/f'{scene}_{frame}_queries.npz')
        if args.binary_cache and target.is_file():
            continue
        with Image.open(args.data / scene / 'color' / f'{frame}.jpg') as rgb:
            image = np.asarray(rgb.convert('RGB'))
        for attempt in range(6):
            if device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            clock = time.monotonic()
            try:
                exported = export_frame(model, image, device, shortest, precision,
                                        Image.Resampling.BILINEAR, with_objectness=args.with_objectness)
                logits, embeddings, resize, pad = exported[:4]
                break
            except torch.cuda.OutOfMemoryError:
                print(f'CUDA OOM for {scene}/{frame} with short edge {shortest}', flush=True)
                if args.fixed_resolution or attempt == 5:
                    raise
            except FloatingPointError:
                if device != 'cuda' or precision != torch.float16:
                    raise
                precision = torch.bfloat16
                print('Retrying nonfinite FP16 output with BF16', flush=True)
                continue
            gc.collect()
            torch.cuda.empty_cache()
            if shortest > 384:
                shortest = max(384, shortest * 3 // 4)
                print(f'Retry with reduced short edge {shortest}', flush=True)
            else:
                device = 'cpu'
                model.cpu()
                print('Retry on CPU in FP32', flush=True)
        row = dict(scene=scene, frame=frame, queries=len(logits), rgb_size=list(image.shape[:2][::-1]),
                   resize=resize, pad=pad, short_edge=shortest, device=device, precision=str(precision),
                   seconds=time.monotonic()-clock,
                   allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device == 'cuda' else 0,
                   reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device == 'cuda' else 0)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix('.part')
        optional = {'objectness':exported[4]} if args.with_objectness else {}
        arrays = dict(query_ids=np.arange(len(logits)), mask_logits=logits,
                      mask_embeddings=embeddings, resize=resize, padded=pad, rgb_size=row['rgb_size'], **optional)
        if args.binary_cache:
            masks = logits > 0
            keep = masks.any(axis=(1, 2))
            arrays = dict(masks=masks[keep], mask_embeddings=embeddings[keep],
                          num_masks=np.asarray(keep.sum()), query_ids=np.flatnonzero(keep))
        with temp.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        temp.replace(target)
        print(json.dumps(row), flush=True)
        rows.append(row)
    (args.out / 'summary.json').write_text(json.dumps(
        dict(seconds=time.monotonic()-start, rows=rows), indent=2))


if __name__ == '__main__':
    main()
