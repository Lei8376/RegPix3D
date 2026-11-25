"""RegPix3D pipeline helpers from audit full view readout."""

import clip

import torch.nn.functional as F

def text_prompts(names):
    model, _ = clip.load('ViT-B/32', device='cuda', jit=False)
    prompts = [f'a {name} in a scene' for name in names[:-1]] + ['other']
    return F.normalize(model.encode_text(clip.tokenize(prompts).cuda()).float(), dim=1)
