"""RegPix3D pipeline helpers from validate plan a target."""

import clip

import torch

from evaluate_scene_fusion import text_bank

def make_banks(vocab,weight_root):
    lseg=text_bank(vocab)
    m,_=clip.load(str(weight_root/'ViT-L-14-336px.pt'),device='cuda',jit=False)
    saved=torch.load(weight_root/'odise-caption.pth',map_location='cpu',mmap=True,
                     weights_only=False)['model']
    w=saved['word_head.text_proj.weight'].cuda().float()
    b=saved['word_head.text_proj.bias'].cuda().float()
    with torch.inference_mode():
        result={}
        for key,(names,_,_) in vocab.items():
            tokens=clip.tokenize([f'a photo of a {n}.' for n in names]).cuda()
            embedded=torch.cat([m.encode_text(t).float() for t in tokens.split(32)])
            result[key]=(lseg[key],torch.nn.functional.normalize(embedded,dim=1),
                         torch.nn.functional.normalize(torch.nn.functional.linear(embedded,w,b),dim=1))
    return result
