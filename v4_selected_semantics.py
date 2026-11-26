"""The selected V4 recipe for a single semantic feature and confidence per vertex."""

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import normalize

from evaluate_v4_point_or_b import choose_consensus, fill_without_projection, per_camera_observations, point_field
from evaluate_v4_point_semantics import sum_region_observations


TARGET_RECIPE = 'v4-selected-20261126-direct-odise-gray-shared037'
REGION_SHARE = .35
COARSE_ODISE_GAIN = .5 ** 1.55
FINE_ODISE_GAIN = 4.
SHARED_LOW_CONFIDENCE = .37


def direct_odise(context, chunk):
    source = context['source']
    pooled = source.new_zeros((len(context['xyz']), source.shape[1]))
    hits = np.zeros(len(pooled), np.int32)
    offset = 0
    for frame in context['frames']:
        valid = frame.query >= 0
        ids = frame.ids[valid]
        query = frame.query[valid] + offset
        for start in range(0, len(ids), chunk):
            sl = slice(start, start + chunk)
            index = torch.as_tensor(ids[sl], device=source.device, dtype=torch.long)
            pooled.index_add_(0, index, source[query[sl]])
        hits[ids] += 1
        offset += len(frame.masks)
    return pooled, hits


def calibrated_semantics(joint, pixel, observations, *, region_only=False):
    clip, native = (normalize(part, dim=1) for part in observations.split((768, 256), dim=1))
    supported = torch.ones(len(pixel), dtype=torch.bool, device=pixel.device) if region_only else observations.norm(dim=1) > 0
    local, coarse, fine = joint.terms(pixel, clip, native, supported)
    if region_only:
        return local + COARSE_ODISE_GAIN * coarse + FINE_ODISE_GAIN * fine
    return local + (COARSE_ODISE_GAIN * coarse + FINE_ODISE_GAIN * fine)


def selected_visible_field(context, joint, chunk):
    vertices, source = context['verts'], context['source']
    choice = choose_consensus(context['ids'], vertices, context['native'],
                              context['camera_seen'], context['kind'], context['agreement'], None)
    selected = per_camera_observations(vertices, context['ids'], choice['keep'],
                                       context['observation'], context['camera'], len(context['xyz']))
    field, archive, _, _ = point_field(context, joint, consensus=(choice, selected), fill_grey=False)
    regional_mass = np.bincount(selected[0], weights=selected[2], minlength=len(vertices))
    direct, hits = direct_odise(context, chunk)
    pixel = context['pixel']
    use_regional = ~choice['unresolved']
    region_supported = use_regional & (regional_mass > 0)
    have_region = np.zeros(len(field), bool)
    have_region[vertices[region_supported]] = True
    mixed = 0
    for start in range(0, len(vertices), chunk):
        end = min(start + chunk, len(vertices))
        sl = slice(start, end)
        ids = vertices[sl]
        region = sum_region_observations(source, selected, start, end)
        # Keep the original calibrated readout for resolved A without usable point evidence.
        keep = use_regional[sl]
        field[ids[keep]] = calibrated_semantics(joint, pixel[ids], region, region_only=True)[keep]
        combine = region_supported[sl] & (hits[ids] > 0)
        if not combine.any():
            continue
        ids = ids[combine]
        region = region[combine]
        region /= torch.as_tensor(regional_mass[sl][combine], dtype=torch.float32, device=field.device)[:, None]
        own = direct[ids] / torch.as_tensor(hits[ids], dtype=torch.float32, device=field.device)[:, None]
        field[ids] = calibrated_semantics(joint, pixel[ids], REGION_SHARE * region + (1 - REGION_SHARE) * own)
        mixed += len(ids)
    recover = np.flatnonzero(context['visible'] & (hits > 0) & ~have_region)
    for start in range(0, len(recover), chunk):
        ids = recover[start:start + chunk]
        field[ids] = calibrated_semantics(joint, pixel[ids], direct[ids])
    return field, archive, mixed, len(recover)


def surface_completion(xyz, normals, owner, targets, seeds, features, *, batch_size=128):
    normals = normals.astype(np.float32)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    tree = cKDTree(xyz[seeds])
    output_ids, output_features = [], []
    for start in range(0, len(targets), batch_size):
        ids = targets[start:start+batch_size]
        # Query the full radius neighborhood. The outer loop just batches memory use.
        neighborhoods = tree.query_ball_point(xyz[ids], .075, workers=2, return_sorted=True)
        rows = np.repeat(np.arange(len(ids)), [len(row) for row in neighborhoods])
        if not len(rows):
            continue
        local = np.concatenate(neighborhoods).astype(np.intp)
        source = seeds[local]
        offset = xyz[ids[rows]] - xyz[source]
        alignment = np.abs(np.einsum('ij,ij->i', normals[source], normals[ids[rows]]))
        plane = np.abs(np.einsum('ij,ij->i', normals[source], offset))
        valid = (alignment >= .92) & (plane <= .015)
        rows, local, offset = rows[valid], local[valid], offset[valid]
        if not len(rows):
            continue
        distance = np.einsum('ij,ij->i',offset,offset)
        order = np.lexsort((local,distance,rows))
        first = order[np.r_[True, np.diff(rows[order]) != 0]]
        nearest = np.zeros(len(ids), dtype=np.intp)
        nearest[rows[first]] = local[first]
        owner_agrees = owner[seeds[local]] == owner[seeds[nearest[rows]]]
        ambiguous = np.zeros(len(ids), dtype=bool)
        ambiguous[rows[~owner_agrees]] = True
        keep = ~ambiguous[rows]
        rows, local = rows[keep], local[keep]
        if not len(rows):
            continue
        a = features[local].float()
        b = features[nearest[rows]].float()
        agreement = (normalize(a,dim=1) * normalize(b,dim=1)).sum(1) >= .75
        supported = torch.as_tensor(rows, device=features.device, dtype=torch.long)[agreement]
        count = torch.bincount(supported,minlength=len(ids))
        good = count >= 3
        values = features.new_zeros((len(ids), features.shape[1]),dtype=torch.float32)
        values.index_add_(0,supported,a[agreement])
        output_ids.append(ids[good.cpu().numpy()])
        output_features.append(values[good] / count[good,None])
    if not output_ids:
        return targets[:0], features[:0].float()
    return np.concatenate(output_ids), torch.cat(output_features)



def selected_point_field(context, joint, normals, *, chunk=4096):
    field, archive, mixed, recovered = selected_visible_field(context, joint, chunk)
    visible = context['visible']
    grey = np.flatnonzero(~visible)
    fill_without_projection(context['xyz'], context['graph'], visible, field, archive['confidence'])
    owner = archive['group'].copy()
    owner[archive['unresolved'] | archive['semantic_conflict']] = -1
    donors = np.flatnonzero(visible & (archive['confidence'] >= .65) & (owner >= 0))
    filled = 0
    if len(grey) and len(donors):
        ids, values = surface_completion(context['xyz'], normals, owner, grey, donors, field[donors])
        field[ids] = values
        filled = len(ids)
    low = ~context['all_a'] | ~visible
    archive['confidence'][low] = SHARED_LOW_CONFIDENCE
    return field, archive, dict(mixed_A=mixed, recovered_direct_odise=recovered,
                                same_surface=filled, shared_low=int(low.sum()))
