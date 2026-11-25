"""RegPix3D pipeline helpers from export odise cached maskclip."""

from unittest.mock import patch

import open_clip

import torch

from torch.nn import functional as F

from odise.modeling.meta_arch.clip import MaskCLIP

def visual_encoder(weights):
    factory=open_clip.create_model_and_transforms
    with patch.object(open_clip,'create_model_and_transforms',
        side_effect=lambda *a,**k:factory(*a,cache_dir=str(weights),**k)):
        model=MaskCLIP(name='ViT-L-14-336').eval().cuda()
    return model

def mask_vectors(model,im,mask,chunk):
    vectors=[]
    for segment in mask.split(chunk):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=model.get_mask_embed(im,segment[None])[0]
        vectors.append(F.normalize(x.float(),dim=-1))
    return torch.cat(vectors,dim=0)
