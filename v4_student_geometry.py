"""Use frozen Sonata affinities to borrow supervision along reliable surface edges."""

import numpy as np
import torch
from torch.nn.functional import normalize

from train_sonata_v1_masks import tensor


def trusted_edges(coord, normal, edges, confidence, propagated):
    """Orient surface edges from a lower-confidence point to a trusted donor."""
    left, right = edges.T
    reverse = confidence[left] > confidence[right]
    point = np.where(reverse, right, left)
    donor = np.where(reverse, left, right)
    trusted = (confidence[donor] >= .65) & ~propagated[donor]
    weaker = confidence[point] < .65
    point, donor = point[trusted & weaker], donor[trusted & weaker]
    unit = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    displacement = coord[donor] - coord[point]
    same_normal = np.abs(np.einsum('ij,ij->i', unit[donor], unit[point])) >= .92
    off_plane = np.maximum(np.abs(np.einsum('ij,ij->i', displacement, unit[point])),
                           np.abs(np.einsum('ij,ij->i', displacement, unit[donor])))
    nearby = np.linalg.norm(displacement, axis=1) <= .05
    keep = same_normal & (off_plane <= .015) & nearby
    return np.column_stack((point[keep], donor[keep]))


@torch.no_grad()
def teacher_with_surface_context(teacher, encoded, inverse, data, ids, selected, maximum_share):
    point, donor = data['trusted_edges'].T
    sampled = ids[selected]
    target_slot = np.full(len(data['coord']), -1, np.int32)
    target_slot[sampled] = np.arange(len(sampled))
    shard_slot = np.full(len(data['coord']), -1, np.int32)
    shard_slot[ids] = np.arange(len(ids))
    eligible = (target_slot[point] >= 0) & (shard_slot[donor] >= 0)
    point, donor = point[eligible], donor[eligible]
    if not len(point):
        return teacher, (len(selected), 0, 0.)

    left = inverse[tensor(shard_slot[point])]
    right = inverse[tensor(shard_slot[donor])]
    distinct = left != right
    left, right = left[distinct], right[distinct]
    distinct = distinct.cpu().numpy()
    point, donor = point[distinct], donor[distinct]
    if not len(point):
        return teacher, (len(selected), 0, 0.)

    destination = tensor(target_slot[point]).long()
    donors, restore = np.unique(donor, return_inverse=True)
    donor_target = normalize(tensor(data['f3d'][donors]), dim=1)[tensor(restore)]
    geometry = (normalize(encoded[left].float(), dim=1)
                * normalize(encoded[right].float(), dim=1)).sum(1)
    semantics = (teacher[destination] * donor_target).sum(1)
    confidence = data['confidence']
    gap = (confidence[donor] - confidence[point]) / (1 - confidence[point])
    strength = ((geometry - .50) / .50).clamp(0, 1)
    strength *= ((semantics - .75) / .25).clamp(0, 1) * tensor(gap)

    evidence = torch.zeros_like(teacher)
    evidence.index_add_(0, destination, donor_target * strength[:, None])
    influence = strength.new_zeros(len(teacher))
    influence.scatter_reduce_(0, destination, strength, reduce='amax')
    influence *= maximum_share
    updated = normalize((1 - influence[:, None]) * teacher
                        + influence[:, None] * normalize(evidence, dim=1), dim=1)
    teacher = torch.where(influence[:, None] > 0, updated, teacher)
    return teacher, (len(selected), int((influence > 0).sum()), float(influence.sum()))
