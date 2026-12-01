"""Distance-decayed context for strictly visible vertices outside all existing A."""

import numpy as np
import torch
from torch.nn.functional import normalize


RADIUS = .10
HOPS = 4
MIN_DONORS = 3
SOFT_COS = .65
WEIGHT_CAP = .15


def candidate_groups(graph, xyz, owner, reliable, points, *, radius=RADIUS, hops=HOPS):
    """Find nearby points of each reliable A along short, normal-consistent mesh paths."""
    reach = step = graph[points]
    for _ in range(1, hops):
        step = step @ graph
        reach = reach + step
    part = reach[:, reliable]
    rows, col = part.nonzero()
    donor = np.flatnonzero(reliable)[col]
    distance = np.linalg.norm(xyz[points[rows]]-xyz[donor], axis=1)
    keep = distance < radius
    rows, distance, donor = rows[keep], distance[keep], donor[keep]
    keys, inverse, count = np.unique(rows.astype(np.int64)*len(xyz)+owner[donor],
                                     return_inverse=True, return_counts=True)
    nearest = np.full(len(keys), np.inf, np.float32)
    np.minimum.at(nearest, inverse, distance)
    matched = count >= MIN_DONORS
    rows, group = np.divmod(keys[matched], len(xyz))
    return rows, group, nearest[matched]


def radiation_evidence(own, row_ids, region, distances, radius):
    similarity = (own[row_ids]*region).sum(1)
    weight = (1-distances/radius).clamp_min(0) * ((similarity-SOFT_COS)/(1-SOFT_COS)).clamp(0, 1)
    summed = own.new_zeros(own.shape)
    summed.index_add_(0, row_ids, region*weight[:, None])
    strength = weight.new_zeros(len(own))
    strength.scatter_reduce_(0, row_ids, weight, reduce='amax')
    return normalize(summed, dim=1), strength


def apply_A_decay(field, prototypes, xyz, surface, visible, in_A, owner, reliable):
    """Update only visible points outside A, using frozen A prototypes and donors."""
    points = np.flatnonzero(visible & ~in_A)
    prototypes = normalize(prototypes, dim=1)
    outputs = []
    for start in range(0, len(points), 256):
        ids = points[start:start+256]
        rows, groups, distances = candidate_groups(surface, xyz, owner, reliable, ids)
        if not len(rows):
            continue
        own = normalize(field[ids], dim=1)
        row_ids = torch.as_tensor(rows, device=field.device, dtype=torch.long)
        d = torch.as_tensor(distances, device=field.device)
        evidence, strength = radiation_evidence(own, row_ids, prototypes[groups], d, RADIUS)
        influence = WEIGHT_CAP*strength
        use = influence > 0
        selected = ids[use.cpu().numpy()]
        field[selected] = ((1-influence[:, None])*own + influence[:, None]*evidence)[use]
        outputs.append(selected)
    return np.concatenate(outputs) if outputs else points[:0]
