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

def activate_state(path, model, optimizer):
    data=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(data['model'])
    optimizer.load_state_dict(data['optimizer'])
    torch.set_rng_state(data['rng'])
    torch.cuda.set_rng_state(data['cuda_rng'])
    return int(data['epoch'])

def persist_state(path,model,optimizer,epoch):
    destination=path.with_suffix('.partial')
    torch.save(dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),destination)
    destination.replace(path)
