"""RegPix3D pipeline helpers from audit scannet200 prompts."""

import clip

import torch

import torch.nn.functional as F

TEMPLATES = {
    'bare': ('{}',),
    'open_scene': ('a {} in a scene',),
    'photo': ('a photo of a {}.',),
    'odise_scene': ('a photo of a {} in the scene.',),
    'spaceformer6': ('a {} in a scene', 'a photo of a {} in a scene', 'a {}',
                     'a photo of a {}', 'there is a {} in the scene', 'a 3d model of a {}'),
}

def encode_prompts(model, names):
    sentences = dict.fromkeys(template.format(name) for group in TEMPLATES.values()
                              for template in group for name in names)
    tokens = clip.tokenize(list(sentences))
    embeddings = torch.cat([model.encode_text(batch.cuda()).float() for batch in tokens.split(32)])
    lookup = {text: i for i, text in enumerate(sentences)}
    result = {}
    for key, group in TEMPLATES.items():
        indices = [[lookup[template.format(name)] for name in names] for template in group]
        vectors = embeddings[torch.as_tensor(indices, device='cuda')]
        if len(group) == 1:
            result[key] = vectors[0]
        else:
            # Keep the natural text feature scale for the native ODISE affine projection.
            mean_norm = vectors.norm(dim=-1, keepdim=True).mean(dim=0)
            result[key] = F.normalize(F.normalize(vectors, dim=-1).mean(dim=0), dim=-1) * mean_norm
    return result

def make_banks(names, root):
    model, _ = clip.load('ViT-B/32', device='cuda', jit=False)
    pixel = {k: F.normalize(v, dim=1) for k, v in encode_prompts(model, names).items()}
    del model
    model, _ = clip.load(str(root / 'ViT-L-14-336px.pt'), device='cuda', jit=False)
    embedded = encode_prompts(model, names)
    del model
    state = torch.load(root / 'odise-caption.pth', map_location='cpu', mmap=True,
                       weights_only=False)['model']
    weight = state['word_head.text_proj.weight'].cuda().float()
    bias = state['word_head.text_proj.bias'].cuda().float()
    return tuple(torch.stack([value[k] for k in TEMPLATES]) for value in (
        pixel, {k: F.normalize(v, dim=1) for k, v in embedded.items()},
        {k: F.normalize(F.linear(v, weight, bias), dim=1) for k, v in embedded.items()},
    ))
