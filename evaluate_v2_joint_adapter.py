"""RegPix3D pipeline helpers from evaluate v2 joint adapter."""

import numpy as np

from scipy import linalg

from evaluate_v2_odise_adapter import centered

def joint_basis(banks, anchors):
    panel = tuple(tuple(centered(a[s]) for a in banks) for s in (slice(0,20),slice(20,None)))
    query = linalg.block_diag(*(np.concatenate(a,axis=1) for a in panel)).astype(np.float32)
    _,singular,rows = linalg.svd(query,full_matrices=False)
    rank = int((singular > singular[0]*1e-5).sum())
    protected = rows[:rank].T
    generic = np.concatenate([centered(a) for a in anchors],axis=1)
    rng = np.random.default_rng(341)
    extras = generic.T @ rng.standard_normal((len(generic),768-rank),dtype=np.float32)
    extras = np.concatenate((extras,extras),axis=0)
    extras -= protected @ (protected.T@extras)
    extension,_ = linalg.qr(extras,mode='economic')
    basis = np.concatenate((protected,extension),axis=1)
    if not np.allclose(query@basis[:,:512]@basis[:,:512].T,query,atol=3e-6):
        raise RuntimeError('The compact space does not preserve the calibration queries')
    covariances = [tuple(x.T@x/len(x) for x in a) for a in panel]
    return query,basis,rank,covariances
