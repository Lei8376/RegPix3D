"""RegPix3D pipeline helpers from train v4 confidence pilot."""

import numpy as np

import torch

SOURCE_ARMS = ('source_equal', 'source_confidence')

def point_weights(confidence, propagated, mode, propagation_share=.02):
    if mode in ('v3_equal','point_equal'):
        return np.ones(len(confidence),np.float32)
    if mode == 'confidence_propagation':
        return np.where(propagated,confidence,1.).astype(np.float32)
    if mode == 'confidence_strong':
        return np.where(propagated,.5*confidence,.25+.75*confidence).astype(np.float32)
    if mode in SOURCE_ARMS:
        weight=(np.ones(len(confidence),np.float32) if mode=='source_equal'
                else np.where(propagated,confidence,.25+.75*confidence).astype(np.float32))
        direct=~propagated
        direct_total=weight[direct].sum(dtype=np.float64)
        propagated_total=weight[propagated].sum(dtype=np.float64)
        if direct_total and propagated_total:
            weight[direct]*=(1-propagation_share)/direct_total
            weight[propagated]*=propagation_share/propagated_total
        elif not (direct_total or propagated_total):
            weight.fill(1.)
        return weight
    return np.where(propagated,confidence,.5+.5*confidence).astype(np.float32)

def load_student_state(checkpoint, model, *, backbone_sha256=None):
    saved_hash = checkpoint.get('frozen_backbone_sha256')
    state = checkpoint['model']
    if saved_hash is None:
        model.load_state_dict(state)
        return
    if saved_hash != backbone_sha256 or any(key.startswith('backbone.') for key in state):
        raise ValueError('Head-only checkpoint requires the matching pretrained Sonata backbone')
    expected = {key for key in model.state_dict() if key.startswith('backbone.')}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != expected or unexpected:
        raise ValueError('Head-only checkpoint does not match the student architecture')


def activate_state(path, model, optimizer, *, backbone_sha256=None):
    data=torch.load(path,map_location='cpu',weights_only=True)
    load_student_state(data, model, backbone_sha256=backbone_sha256)
    optimizer.load_state_dict(data['optimizer'])
    torch.set_rng_state(data['rng'])
    torch.cuda.set_rng_state(data['cuda_rng'])
    return int(data['epoch'])

def persist_state(path, model, optimizer, epoch, *, backbone_sha256=None):
    destination=path.with_suffix('.partial')
    state = model.state_dict()
    payload = dict(epoch=epoch, model=state, optimizer=optimizer.state_dict(),
                   rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    if backbone_sha256 is not None:
        if any(parameter.requires_grad for parameter in model.backbone.parameters()):
            raise ValueError('Head-only checkpoints require a frozen backbone')
        payload['model'] = {key: value for key, value in state.items() if not key.startswith('backbone.')}
        payload['frozen_backbone_sha256'] = backbone_sha256
    torch.save(payload, destination)
    destination.replace(path)
