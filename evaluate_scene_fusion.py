"""RegPix3D pipeline helpers from evaluate scene fusion."""

from project_paths import LABEL_TABLE

import csv

import runpy

import clip

import torch

from evaluate import NYU20

from measure_projected_mask_disagreement import NYU20_NAMES

DEFAULT_TSV = LABEL_TABLE

def load_vocabulary(constants, table):
    constants = runpy.run_path(str(constants))
    names = tuple(constants['CLASS_LABELS_200'])
    ids = list(constants['VALID_CLASS_IDS_200'])
    with table.open() as f:
        tsv = list(csv.DictReader(f, delimiter='\t'))
    raw_to_id = {r['raw_category']: int(r['id']) for r in tsv}
    if set(ids) - set(raw_to_id.values()):
        raise ValueError('ScanNet label table is missing official 200-class IDs')
    class_by_id = {k:i for i,k in enumerate(ids)}
    fine_map = {s:class_by_id.get(i,-1) for s,i in raw_to_id.items()}
    coarse_indices = {s:i for i,s in enumerate(NYU20)}
    coarse_map = {r['raw_category']:coarse_indices.get(int(r['nyu40id']),-1) for r in tsv}
    coarse_map.update({name:i for i,name in enumerate(NYU20_NAMES.values())})
    return {
        '200': (names, {name:i for i,name in enumerate(names)}, fine_map),
        '20': (tuple(NYU20_NAMES.values()), coarse_map, None),
    }

def text_bank(vocab):
    model,_ = clip.load('ViT-B/32', device='cuda', jit=False)
    with torch.inference_mode():
        texts={}
        for key,(names,_,_) in vocab.items():
            # The frozen LSeg text branch takes bare labels. Names first enter at readout.
            tokens=clip.tokenize(names).cuda()
            encoded=torch.cat([model.encode_text(t).float() for t in tokens.split(32)])
            texts[key]=torch.nn.functional.normalize(encoded,dim=1)
    del model
    torch.cuda.empty_cache()
    return texts
