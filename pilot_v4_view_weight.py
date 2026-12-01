"""Cross-view semantic reproducibility for continuous V5 confidence."""

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn.functional import normalize


def gpu(x):
    return torch.as_tensor(x, device='cuda')


def halves(scene, joint, frames, n, *, base, chunk=4096, accumulator_device="cuda"):
    # Each camera belongs to exactly one half; normalize camera means before pooling.
    groups = sorted(set(f.camera for f in frames))
    sums = torch.zeros((2,n,768), device=accumulator_device)
    for j, camera in enumerate(groups):
        observations = torch.zeros_like(sums[0])
        for f in frames:
            if f.camera != camera:
                continue
            folder = base/'evidence'/scene
            ids_path = folder/f'ids-{f.name}.npy'
            if ids_path.is_file():
                np.testing.assert_array_equal(np.load(ids_path), f.ids)
            ls = gpu(np.load(folder/f'pixel-{f.name}.npy')).float()
            with np.load(base/'maskclip'/f'{scene}_{f.name}.npz') as z:
                clip = gpu(z['maskclip']).float()
            native = gpu(f.embeddings).float()
            for lo in range(0,len(ls),chunk):
                sl = slice(lo,lo+chunk)
                q = gpu(f.query[sl]).long()
                y = joint.pixel_only(ls[sl])
                if (q>=0).any():
                    valid = q>=0
                    px,r20,r200 = joint.terms(ls[sl][valid],clip[q[valid]],native[q[valid]],torch.ones_like(q[valid]))
                    y[valid] = px + (.5**1.55)*r20 + 4*r200
                ids = torch.as_tensor(f.ids[sl], device=accumulator_device, dtype=torch.long)
                observations[ids] += normalize(y, dim=1).to(accumulator_device)
        sums[j%2] += normalize(observations,dim=1)
    return normalize(sums,dim=2)


def view_reliability(h, ctx, meta):
    measured = (h.norm(dim=2)>.5).all(0)
    score = (h[0]*h[1]).sum(1)
    # Estimate the two A prototypes only from their own camera-half features.
    # A membership stays fixed and may have used both halves during construction.
    ids, aa = (torch.as_tensor(ctx[key], device=h.device, dtype=torch.long) for key in ('ids', 'aa'))
    protos = []
    counts = []
    for half in h:
        known = half.norm(dim=1)>.5
        selected = known[ids]
        counts.append(torch.bincount(aa[selected], minlength=ctx['a_count']))
        proto = half.new_zeros(ctx['a_count'],768)
        for points, regions in zip(ids[selected].split(8192), aa[selected].split(8192), strict=True):
            proto.index_add_(0, regions, half[points])
        protos.append(normalize(proto,dim=1))
    usable = (counts[0]>=2)&(counts[1]>=2)
    r = (protos[0]*protos[1]).sum(1)
    n = torch.bincount(ids[usable[aa]],minlength=len(score))
    total = torch.zeros_like(score).index_add_(0,ids[usable[aa]],r[aa[usable[aa]]])
    # Require direct evidence from both halves before changing any point weight.
    score = torch.where(n>0,.5*(score+total/n.clamp_min(1)),score).cpu().numpy()
    use = measured.cpu().numpy() & ~meta['unobserved']
    c = meta['confidence']
    rel = np.zeros_like(c)
    for level in np.unique(c[use]):
        sel = use & (c==level)
        rel[sel] = 2*(rankdata(score[sel])-.5)/sel.sum()-1
    return use, rel
