"""Experimental pointwise semantic consensus over V4's frozen geometric regions."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluate_f3d_calibrated_weights import COARSE, FINE
from evaluate_v4_point_or_b import choose_consensus, per_camera_observations
from evaluate_v4_point_semantics import sum_region_observations
from evaluate_v4_threshold_sweep import keys


def view_quality(xyz, normals, centers, points, frames):
    direction = centers[frames] - xyz[points]
    distance = np.linalg.norm(direction, axis=1)
    facing = np.abs((direction * normals[points]).sum(1)) / np.maximum(distance, 1e-6)
    return (.35 + .65 * np.minimum(facing, 1.0)) / (1.0 + (distance / 3.0) ** 2)


def rank_observations(ctx, xyz, normals, centers, vertices, observations):
    rows, queries, weights = observations
    frame_by_query = np.asarray([f for f, _ in keys(ctx['frames'])], np.int32)
    quality = np.empty(len(rows), np.float32)
    for start in range(0, len(rows), 65536):
        part = slice(start, start + 65536)
        quality[part] = view_quality(xyz, normals, centers, vertices[rows[part]],
                                     frame_by_query[queries[part]])
    return quality, (rows, queries, weights * (.20 + .80 * quality) ** 2)


def choose_region_semantics(ctx, normals, centers):
    """Use view-ranked regional hypotheses when deciding which A supports a point."""
    rows, _, weight = ctx['observation']
    xyz = ctx['xyz']
    membership = ctx['ids']
    quality, ranked = rank_observations(ctx, xyz, normals, centers, membership, ctx['observation'])
    denominator = np.bincount(rows, weights=weight, minlength=len(membership))
    quality_mean = np.bincount(rows, weights=weight * quality, minlength=len(membership))
    quality_mean /= np.maximum(denominator, 1e-6)
    native = torch.empty_like(ctx['native'])
    for start in range(0, len(membership), 4096):
        stop = min(start + 4096, len(membership))
        value = sum_region_observations(ctx['source'][:, 768:], ranked, start, stop)
        native[start:stop] = normalize(value, dim=1)
    # Keep the existing spatial support and local LSeg checks. Use view quality
    # to break close decisions between two observed regional hypotheses.
    local = ctx['agreement'] + .25 * quality_mean.astype(np.float32)
    selected = choose_consensus(membership, ctx['verts'], native, ctx['camera_seen'],
                                ctx['kind'], local, None)
    observations = per_camera_observations(ctx['verts'], membership, selected['keep'],
                                           ctx['observation'], ctx['camera'], len(xyz))
    _, observations = rank_observations(ctx, xyz, normals, centers, ctx['verts'], observations)
    return selected, observations


def calibrated_semantics(joint, pixel, observations, strength=1.0):
    clip, native = (normalize(x, dim=1) for x in observations.split((768, 256), 1))
    have = observations.norm(dim=1) > 0
    local, coarse, fine = joint.terms(pixel, clip, native, have)
    return local + strength * (COARSE * coarse + FINE * fine)


def regional_strength(pixel_agreement, regional_agreement):
    """Protect stable pixel evidence when the independent regional views disagree."""
    return (1.0 + 1.25 * (regional_agreement - pixel_agreement)).clamp(.45, 1.55)


def outside_witnesses(ctx, normals, centers, ids, reprojected_frames):
    """Recover a point's own regional support where no first-pass A covers it."""
    lookup = np.full(len(ctx['xyz']), -1, np.int32)
    lookup[ids] = np.arange(len(ids), dtype=np.int32)
    frames = ctx['frames']
    offsets = np.r_[0, np.cumsum([len(frame.masks) for frame in frames])]
    cameras = defaultdict(list)
    for i, frame in enumerate(frames):
        cameras[frame.camera].append(i)

    device = ctx['source'].device
    accumulated = torch.zeros((len(ids), 1024), device=device)
    camera_sum = torch.zeros_like(accumulated)
    independent = np.zeros(len(ids), np.int16)
    total_weight = np.zeros(len(ids), np.float32)
    for camera in sorted(cameras):
        camera_sum.zero_()
        best = np.zeros(len(ids), np.float32)
        for i in cameras[camera]:
            frame = frames[i]
            rows = lookup[frame.ids]
            valid = (rows >= 0) & (frame.query >= 0)
            local, queries = rows[valid], frame.query[valid]
            if frame.name in reprojected_frames:
                with np.load(reprojected_frames[frame.name], allow_pickle=False) as record:
                    grey = lookup[record['ids']]
                    projected = (grey >= 0) & (record['query'] >= 0) & (record['err'] <= .15)
                    local = np.r_[local, grey[projected]]
                    queries = np.r_[queries, record['query'][projected]]
            if not len(local):
                continue
            score = view_quality(ctx['xyz'], normals, centers, ids[local], np.full(len(local), i, np.int32))
            weight = ((.20 + .80 * score) ** 2).astype(np.float32, copy=False)
            np.maximum.at(best, local, weight)
            camera_sum.index_add_(0, torch.as_tensor(local, device=device, dtype=torch.long),
                                  ctx['source'][offsets[i] + queries] * torch.as_tensor(weight, device=device)[:, None])
        observed = np.flatnonzero(best > 0)
        independent[observed] += 1
        total_weight[observed] += best[observed]
        for start in range(0, len(observed), 4096):
            rows = observed[start:start + 4096]
            clip, native = (normalize(value, dim=1) for value in camera_sum[rows].split((768, 256), 1))
            accumulated[rows] += torch.cat((clip, native), dim=1) * torch.as_tensor(best[rows], device=device)[:, None]

    agreement = accumulated[:, 768:].norm(dim=1).cpu().numpy() / np.maximum(total_weight, 1e-6)
    accepted = (independent >= 2) & (agreement >= .80)
    return ids[accepted], accumulated[accepted], agreement[accepted]
