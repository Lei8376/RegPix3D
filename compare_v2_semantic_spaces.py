"""RegPix3D pipeline helpers from compare v2 semantic spaces."""

from project_paths import PROJECT

import clip

import numpy as np

import torch

WEIGHTS = PROJECT / 'weights'

PROMPTS = ('{}', 'a photo of a {}.', 'a {} in a scene.')

ANCHOR_PROMPTS = ('{}', 'a photo of a {}.', 'a close-up of a {}.', 'a {} in the distance.')

def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-10)

@torch.inference_mode()
def encode(checkpoint, phrases, batch=64):
    model, _ = clip.load(checkpoint, device='cuda', jit=False)
    tokens = clip.tokenize(phrases)
    vectors = [model.encode_text(x.cuda()).float().cpu().numpy() for x in tokens.split(batch)]
    del model
    torch.cuda.empty_cache()
    return np.concatenate(vectors)

def raw_query_features(vectors, classes):
    templates = vectors.reshape(len(PROMPTS), classes, -1)
    norm = np.linalg.norm(templates, axis=2, keepdims=True)
    mean = (templates / norm.clip(min=1e-10)).mean(0)
    return unit(mean) * norm.mean(0)

def build_banks(names, anchors):
    prompts = [p.format(n) for p in PROMPTS for n in names]
    calibration = [p.format(n) for p in ANCHOR_PROMPTS for n in anchors]
    all_text = prompts + calibration
    raw_b = encode('ViT-B/32', all_text)
    raw_l = encode(str(WEIGHTS / 'ViT-L-14-336px.pt'), all_text)
    state = torch.load(WEIGHTS / 'odise-caption.pth', map_location='cpu',
                       mmap=True, weights_only=False)['model']
    weight = state['word_head.text_proj.weight'].float().numpy().copy()
    bias = state['word_head.text_proj.bias'].float().numpy().copy()
    queries_b = raw_query_features(raw_b[:len(prompts)], len(names))
    queries_l = raw_query_features(raw_l[:len(prompts)], len(names))
    banks = (unit(queries_b), unit(queries_l), unit(queries_l @ weight.T + bias))
    anchor_b = raw_b[len(prompts):]
    anchor_l = raw_l[len(prompts):]
    anchors = (unit(anchor_b), unit(anchor_l), unit(anchor_l @ weight.T + bias))
    return banks, anchors, weight
