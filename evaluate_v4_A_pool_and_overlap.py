"""Evaluate fixed V4 A prototypes, then overlap resolution, with exact outside-A controls."""

import argparse
import gc
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_A_prototype_pooling import CHUNK, point_sources
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_odise_point_and_surface import point_variants
from evaluate_v4_outside_A_semantics import apply_gray_completion
from evaluate_v4_point_or_b import choose_consensus, prepare_point_context
from evaluate_v4_point_semantics import sum_region_observations
from evaluate_v4_selected_holdout import score_labels
from evaluate_v4_threshold_sweep import keys, load_scene
from evaluate_v4_view_semantics import V3, V4, VOCABS, camera_centers, readout
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from sonata_full_data import ThermalGuard, save_json, split_lists
from sonata_teacher_readout import label_maps, metrics, train_ground_truth
from v4_view_semantics import COARSE, FINE, calibrated_semantics, view_quality


POOLS = ('point_mean', 'unit_mean', 'teacher_equal', 'teacher_first', 'camera_quality', 'matched_cameras')
RULES = ('fixed', 'compatible_mean', 'pooled_consensus', 'winner', 'local_evidence')
CORE_POOLS = ('core_hard', 'core_soft', 'core_lseg_only', 'core_odise_only')
CORE_MARGIN = .03
SEED = 'v4-A-prototype-overlap-confirmation-20261126'
CORE_SEED = 'v4-A-core-teacher-choice-independent-20261126'
SOFT_SEED = 'v4-A-core-soft-weight-confirmation-20261126'
SOFT_GRID = {
    f'soft_m{threshold:g}_up{up:g}_down{down:g}': (threshold, up, down)
    for threshold, (up, down) in product(
        (.015, .03, .06),
        ((1.25, .90), (1.50, .80), (1.50, 1.), (2., 1.), (1., .90)),
    )
}
SOFT_GRID['soft_m0.03_up2_down0.85'] = (.03, 2., .85)
SOFT_CONTROLS = ('plain_sum', 'point_mean', 'unit_mean', 'teacher_equal', 'core_soft')
DIRECT_SHARES = {'direct_odise50': .50, 'direct_odise60': .60}


def load_context(scene, work, joint):
    evidence, meta, xyz, frames, _, visible = load_scene(
        work/'evidence', scene, dict(anchor_seed=374, anchors=1))
    anchors = SceneAnchors(evidence, xyz, frames, indexed=True, indexed_proposals=True,
                           bank_device='cpu', prefetch_io=True)
    regions, _ = anchors.schedule(first_only=False)
    data = region_arrays(regions, anchors, False, visible)
    core = np.concatenate([np.isin(r.points, r.core) for r in regions])
    banks = anchors.banks
    prepared = (meta, frames, data, anchors.point_masks)
    geometry = (xyz, anchors.graph)
    del anchors, regions
    ctx = prepare_point_context(scene, work, evidence, joint, prepared=prepared,
                                geometry=geometry, pixel_stats=banks[2:])
    return ctx, core, (banks[0], banks[1], banks[3])


def camera_inputs(scene, ctx, banks, normals, chunk):
    """Apply the same depth-valid angle/distance weight to each teacher's observations."""
    frames = ctx['frames']
    xyz = ctx['xyz']
    centers = camera_centers(scene, frames)
    cameras, bank, have = banks
    grouped = {c: np.flatnonzero([f.camera == c for f in frames]) for c in cameras}
    query_frames = np.asarray([f for f, _ in keys(frames)], np.int32)
    rows, queries, prior = ctx['observation']
    weighted = np.empty_like(prior)
    for start in range(0, len(rows), 65536):
        sl = slice(start, start+65536)
        q = view_quality(xyz, normals, centers, ctx['ids'][rows[sl]], query_frames[queries[sl]])
        weighted[sl] = prior[sl] * (.20 + .80*q)**2

    average = torch.zeros_like(ctx['pixel'])
    direct = ctx['source'].new_zeros((len(xyz), 1024))
    direct_mass = np.zeros(len(xyz), np.float32)
    offsets = np.r_[0, np.cumsum([len(f.masks) for f in frames])]
    for i, c in enumerate(cameras):
        indices = grouped[c]
        # The LSeg cache has one normalized descriptor per camera group and vertex.
        center = centers[indices].mean(0, keepdims=True)
        ids = np.flatnonzero(have[i])
        quality = view_quality(xyz, normals, center, ids, np.zeros(len(ids), np.int32))
        weights = (.20 + .80*quality)**2
        for start in range(0, len(ids), chunk):
            sl = slice(start, start+chunk)
            ix = ids[sl]
            w = torch.as_tensor(weights[sl], device='cuda')
            average[ix] += bank[i, ix].to('cuda', dtype=torch.float32) * w[:, None]

        # Divide multiple same-camera observations of a vertex before applying geometry.
        valid_frames = [(j, mask, frames[j].ids[mask])
                        for j in indices for mask in [frames[j].query >= 0]]
        visits = np.zeros(len(xyz), np.int16)
        for _, _, pts in valid_frames:
            visits[pts] += 1
        for j, mask, pts in valid_frames:
            query = offsets[j] + frames[j].query[mask]
            quality = view_quality(xyz, normals, centers, pts, np.full(len(pts), j, np.int32))
            weights = (.20 + .80*quality)**2 / visits[pts]
            direct_mass[pts] += weights
            for start in range(0, len(pts), chunk):
                sl = slice(start, start+chunk)
                w = torch.as_tensor(weights[sl], device='cuda')
                direct[pts[sl]] += ctx['source'][query[sl]] * w[:, None]
    return normalize(average, dim=1), direct, direct_mass, (rows, queries, weighted)


def matched_pixels(ctx, banks, start, stop):
    """Use LSeg on the same projected surface and camera as an A's ODISE mask."""
    cameras, bank, _ = banks
    present = sorted({f.camera for f in ctx['frames'] if len(f.masks)})
    columns = {c: i for i, c in enumerate(cameras)}
    pixels = ctx['pixel'][ctx['ids'][start:stop]].clone()
    seen = ctx['camera_seen'][start:stop]
    pixel_sum = torch.zeros_like(pixels)
    for j, c in enumerate(present):
        at = np.flatnonzero(seen[:, j])
        if len(at):
            pixel_sum[at] += bank[columns[c], ctx['ids'][start+at]].to('cuda', dtype=torch.float32)
    observed = seen.any(1)
    pixels[observed] = normalize(pixel_sum[observed], dim=1)
    return pixels


def mix_odise(ctx, observation, raw, mass, start, stop):
    ids = ctx['ids'][start:stop]
    group, _, weight = observation
    left, right = np.searchsorted(group, (start, stop))
    regional_mass = np.bincount(group[left:right]-start, weights=weight[left:right],
                                minlength=len(ids)).astype(np.float32)
    regional = sum_region_observations(ctx['source'], observation, start, stop)
    regional /= torch.as_tensor(regional_mass.clip(1e-12), device='cuda')[:, None]
    personal = raw[ids] / torch.as_tensor(np.asarray(mass[ids], np.float32).clip(1e-12),
                                        device='cuda')[:, None]
    observed = regional_mass > 0
    have_both = observed & (mass[ids] > 0)
    regional[have_both] = .35*regional[have_both] + .65*personal[have_both]
    regional[~observed] = personal[~observed]
    return regional


def teacher_terms(ctx, joint, raw, hits, start, stop):
    local = ctx['pixel'][ctx['ids'][start:stop]]
    odise = mix_odise(ctx, ctx['observation'], raw, hits, start, stop)
    clip, native = (normalize(x, dim=1) for x in odise.split((768, 256), 1))
    have = odise.norm(dim=1) > 0
    ls, coarse, fine = joint.terms(local, clip, native, have)
    return ls, coarse, fine, have


def core_reference(ctx, joint, raw, hits, core, chunk):
    """Construct a symmetric LSeg/ODISE visual reference from the core U of each A."""
    sums = ctx['pixel'].new_zeros((ctx['a_count'], 768))
    aa = ctx['aa']
    counts = torch.zeros(ctx['a_count'], device='cuda', dtype=torch.int32)
    for start in range(0, len(aa), chunk):
        stop = min(start+chunk, len(aa))
        member = core[start:stop]
        if not member.any():
            continue
        ls, coarse, fine, have = teacher_terms(ctx, joint, raw, hits, start, stop)
        symmetric = normalize(normalize(ls, dim=1) + normalize(coarse+fine, dim=1), dim=1)
        groups = torch.as_tensor(aa[start:stop][member], device='cuda', dtype=torch.long)
        valid = have[member] & (ls[member].norm(dim=1) > 0)
        sums.index_add_(0, groups, symmetric[member]*valid[:, None])
        counts.index_add_(0, groups, valid.to(torch.int32))
    return sums, counts


def similarity_to_core(ls, coarse, fine, have, u_sums, u_counts, core, groups):
    ls_unit, od_unit = normalize(ls, dim=1), normalize(coarse+fine, dim=1)
    reference = u_sums[groups]
    local_valid = have & (ls.norm(dim=1) > 0)
    exclude_own = torch.as_tensor(core, device='cuda') & local_valid
    # A point in U cannot use its own descriptor in the teacher-selection comparison.
    reference[exclude_own] -= normalize(ls_unit[exclude_own] + od_unit[exclude_own], dim=1)
    supported = (u_counts[groups] - exclude_own.to(torch.int32)) > 0
    eligible = supported & local_valid & (reference.norm(dim=1) > 0)
    delta = ((od_unit-ls_unit)*normalize(reference, dim=1)).sum(1)
    return delta, eligible, ls_unit


def core_pool_values(ls, coarse, fine, calibrated, delta, eligible, ls_unit):
    regional = COARSE*coarse + FINE*fine
    od_out, ls_out = normalize(regional, dim=1), ls_unit
    original = normalize(calibrated, dim=1)
    hard = torch.where(delta[:, None] > 0, od_out, ls_out)
    use_hard = eligible & (delta.abs() > 1e-6)
    scale = torch.where(delta > CORE_MARGIN, 2., torch.where(delta < -CORE_MARGIN, .5, 1.))
    soft = normalize(ls + scale[:, None]*regional, dim=1)
    return {
        'core_hard': torch.where(use_hard[:, None], hard, original),
        'core_soft': torch.where(eligible[:, None], soft, original),
        'core_lseg_only': torch.where(eligible[:, None], ls_out, original),
        'core_odise_only': torch.where(eligible[:, None], od_out, original),
    }, [eligible, use_hard & (delta > 0), use_hard & (delta < 0), eligible & (delta.abs() > CORE_MARGIN)]


def add_soft_prototypes(sums, tuning, dst, ls, od, calibrated, delta, eligible, activity,
                        region_gain=None):
    # Reuse the same per-point feature for the same gain across threshold settings.
    features = {1.: normalize(calibrated, dim=1)}
    thresholds = {threshold for threshold, _, _ in tuning.values()}
    pos = {threshold: eligible & (delta > threshold) for threshold in thresholds}
    neg = {threshold: eligible & (delta < -threshold) for threshold in thresholds}
    for i, (name, (threshold, up, down)) in enumerate(tuning.items()):
        for gain in (up, down):
            if gain not in features:
                features[gain] = normalize(ls+gain*od, dim=1)
        vector = features[1.]
        if up != 1.:
            vector = torch.where(pos[threshold][:, None], features[up], vector)
        if down != 1.:
            vector = torch.where(neg[threshold][:, None], features[down], vector)
        if region_gain is not None:
            gain = region_gain[dst]
            override = gain >= 0
            vector = torch.where(override[:, None], normalize(ls+gain[:, None]*od, dim=1), vector)
        sums[name].index_add_(0, dst, vector)
        if up != 1.:
            activity[i, 0] += pos[threshold].sum()
        if down != 1.:
            activity[i, 1] += neg[threshold].sum()


def prototype_inputs(ctx, banks, source, weighted, chunk, joint, pools, core, truth=None,
                     score_memberships=False, region_gain=None):
    raw, hits, direct = source
    ids, memberships = ctx['ids'], ctx['aa']
    count = ctx['a_count']
    averages = {'plain_sum', 'point_mean', 'unit_mean', 'teacher_equal'} & pools
    core_arms = set(CORE_POOLS) & pools
    tuning = {p: SOFT_GRID[p] for p in SOFT_GRID if p in pools}
    direct_weights = {p: share for p, share in DIRECT_SHARES.items() if p in pools}
    source_pools = {'teacher_first', 'camera_quality', 'matched_cameras'} & pools
    values = {name: ctx['pixel'].new_zeros((count, 768))
              for name in averages | core_arms | tuning.keys() | direct_weights.keys()}
    decisions = torch.zeros((2, 4), device='cuda', dtype=torch.int64)
    activity = torch.zeros((len(tuning), 2), device='cuda', dtype=torch.int64)
    teacher_audit = {n: np.zeros(6, np.int64) for n in VOCABS} if truth is not None else {}
    member_predictions = {
        name: {n: np.empty(len(ids), np.int16) for n in VOCABS}
        for name in ('point_v4', *(p+'_point' for p in direct_weights))
    } if score_memberships else {}
    if core_arms or tuning:
        u_sums, u_counts = core_reference(ctx, joint, raw, hits, core, chunk)
    teacher_px = {name: ctx['pixel'].new_zeros((count, 512)) for name in source_pools | {'local'}}
    teacher_od = {name: ctx['pixel'].new_zeros((count, 1024)) for name in source_pools | {'local'}}
    conflict = ctx['pixel'].new_zeros((count, 256))
    for start in range(0, len(ids), chunk):
        stop = min(start+chunk, len(ids))
        sl = slice(start, stop)
        points = ids[sl]
        dst = torch.as_tensor(memberships[sl], device='cuda', dtype=torch.long)
        local = ctx['pixel'][points]
        odise = mix_odise(ctx, ctx['observation'], raw, hits, start, stop)
        maskclip, native = tuple(normalize(x, dim=1) for x in odise.split((768, 256), 1))
        odise_unit = torch.cat((maskclip, native), dim=1)
        teacher_px['local'].index_add_(0, dst, local)
        teacher_od['local'].index_add_(0, dst, odise_unit)
        conflict.index_add_(0, dst, ctx['native'][sl])
        if 'teacher_first' in source_pools:
            teacher_px['teacher_first'].index_add_(0, dst, local)
            teacher_od['teacher_first'].index_add_(0, dst, odise_unit)
        if 'matched_cameras' in source_pools:
            teacher_px['matched_cameras'].index_add_(0, dst, matched_pixels(ctx, banks, start, stop))
            teacher_od['matched_cameras'].index_add_(0, dst, odise_unit)
        if 'camera_quality' in source_pools:
            quality_px, quality_raw, quality_mass, quality_observations = weighted
            quality_odise = mix_odise(ctx, quality_observations, quality_raw, quality_mass, start, stop)
            quality_odise = torch.cat([normalize(x, dim=1) for x in quality_odise.split((768, 256), 1)], dim=1)
            teacher_px['camera_quality'].index_add_(0, dst, quality_px[points])
            teacher_od['camera_quality'].index_add_(0, dst, quality_odise)
        if averages or core_arms or tuning or direct_weights or score_memberships:
            have = odise.norm(dim=1) > 0
            ls, coarse, fine = joint.terms(local, maskclip, native, have)
            calibrated = torch.where(have[:, None], ls + COARSE*coarse + FINE*fine, direct[points])
            if member_predictions:
                for n, labels in joint.classify(calibrated).items():
                    member_predictions['point_v4'][n][sl] = labels
            if direct_weights:
                od = coarse + fine
                for name, share in direct_weights.items():
                    summed = (1-share)*ls + share*od
                    values[name].index_add_(0, dst, summed)
                    if member_predictions:
                        for n, labels in joint.classify(summed).items():
                            member_predictions[name+'_point'][n][sl] = labels
            if 'plain_sum' in averages:
                values['plain_sum'].index_add_(0, dst, ls+coarse+fine)
            if 'point_mean' in averages:
                values['point_mean'].index_add_(0, dst, calibrated)
            if 'unit_mean' in averages:
                values['unit_mean'].index_add_(0, dst, normalize(calibrated, dim=1))
            if 'teacher_equal' in averages:
                equal = normalize(ls, dim=1) + normalize(coarse+fine, dim=1)
                values['teacher_equal'].index_add_(0, dst, equal)
            use_core = core[sl]
            if core_arms or tuning:
                delta, eligible, ls_unit = similarity_to_core(
                    ls, coarse, fine, have, u_sums, u_counts, use_core, dst)
            if tuning:
                add_soft_prototypes(values, tuning, dst, ls, COARSE*coarse+FINE*fine,
                                    calibrated, delta, eligible, activity, region_gain)
            if core_arms:
                candidates, observations = core_pool_values(
                    ls, coarse, fine, calibrated, delta, eligible, ls_unit)
                for name in core_arms:
                    values[name].index_add_(0, dst, candidates[name])
                mask = torch.as_tensor(use_core, device='cuda')
                votes = torch.stack(observations, dim=1)
                decisions[0] += (votes & mask[:, None]).sum(0)
                decisions[1] += (votes & ~mask[:, None]).sum(0)
                if teacher_audit:
                    eligible = observations[0].cpu().numpy()
                    guesses = [joint.classify(candidates[name][eligible])
                               for name in ('core_lseg_only', 'core_odise_only', 'core_hard')]
                    for n in VOCABS:
                        target = truth[n][points[eligible]]
                        ls, od, hard = [g[n] for g in guesses]
                        different = (target >= 0) & (ls != od)
                        ls_right = different & (ls == target)
                        od_right = different & (od == target)
                        teacher_audit[n] += [different.sum(), ls_right.sum(), od_right.sum(),
                                             (different & (hard == target)).sum(),
                                             (ls_right & (hard == target)).sum(),
                                             (od_right & (hard == target)).sum()]
    sizes = torch.as_tensor(np.bincount(memberships, minlength=count), device='cuda')
    features = {name: value/sizes[:, None] for name, value in values.items()}
    for name in source_pools:
        features[name] = calibrated_semantics(joint, normalize(teacher_px[name], dim=1), teacher_od[name])
    return (features, normalize(conflict, dim=1), normalize(teacher_px['local'], dim=1),
            normalize(teacher_od['local'][:, 768:], dim=1), decisions.cpu().tolist(),
            teacher_audit, dict(zip(tuning, activity.cpu().tolist(), strict=True)), member_predictions)


def overlap_agreement(ctx, lseg, native, raw, hits, overlap, chunk):
    """Keep the geometric/camera scores and add local two-teacher agreement."""
    adjustments = ctx['agreement'].copy()
    active = np.flatnonzero(overlap[ctx['ids']])
    for start in range(0, len(active), chunk):
        rows = active[start:start+chunk]
        ids, regions = ctx['ids'][rows], ctx['aa'][rows]
        p = (ctx['pixel'][ids]*lseg[regions]).sum(1)
        supported = torch.as_tensor(hits[ids] > 0, device='cuda') & (native[regions].norm(dim=1) > 0)
        o = (normalize(raw[ids, 768:], dim=1)*native[regions]).sum(1)
        agreement = torch.where(supported, (p+o)/2, p)
        adjustments[rows] += .75*agreement.cpu().numpy()
    return adjustments


def overlap_vectors(ctx, prototypes, selection, direct, active, winner, chunk, row_weights=None):
    verts = ctx['verts']
    active = active[verts]
    present = np.flatnonzero(active)
    if not len(present):
        return verts[:0], prototypes[:0]
    pos = np.full(len(ctx['xyz']), -1, np.int32)
    pos[verts[present]] = np.arange(len(present))
    rows = np.flatnonzero(selection['keep']) if not winner else selection['chosen'][present]
    owners = pos[ctx['ids'][rows]]
    keep = owners >= 0
    rows, owners = rows[keep], owners[keep]
    weights = row_weights[rows] if row_weights is not None else None
    size = np.bincount(owners, weights=weights, minlength=len(present))
    selected = prototypes.new_zeros((len(present), 768))
    for start in range(0, len(rows), chunk):
        sl = slice(start, start+chunk)
        index = torch.as_tensor(owners[sl], device='cuda', dtype=torch.long)
        vector = prototypes[ctx['aa'][rows[sl]]]
        if weights is not None:
            vector = vector * torch.as_tensor(weights[sl], device='cuda', dtype=vector.dtype)[:, None]
        selected.index_add_(0, index, vector)
    selected /= torch.as_tensor(size.clip(1), device='cuda', dtype=selected.dtype)[:, None]
    unresolved = selection['unresolved'][present] | (size == 0)
    selected[unresolved] = direct[verts[present[unresolved]]]
    return verts[present], selected


def run(scene, work, joint, maps, arms, chunk, deployment_arm=None, audit_core=False,
        score_memberships=False):
    deploy = (deployment_arm,) if isinstance(deployment_arm, str) else (deployment_arm or ())
    ctx, core, banks = load_context(scene, work, joint)
    _, baseline, archive, _, _ = point_variants(ctx, joint, chunk, keep_base=False, fill_grey=False)
    truth, _ = train_ground_truth(scene, V3/'geometry', maps)
    with np.load(V3/'geometry/train'/f'{scene}.npz', allow_pickle=False) as saved:
        normals = saved['normal']
    apply_gray_completion(ctx, normals, baseline, archive)
    original_pred = readout(joint, baseline)
    if not deploy:
        del baseline, archive
    source = point_sources(ctx, joint)
    multiplicity = np.bincount(ctx['ids'], minlength=len(ctx['xyz']))
    in_A = multiplicity > 0
    assert ctx['visible'][in_A].all()
    single, overlap = multiplicity == 1, multiplicity > 1
    core_U = np.zeros_like(in_A)
    core_U[ctx['ids'][core]] = True

    def choose(native, agreement):
        return choose_consensus(ctx['ids'], ctx['verts'], native, ctx['camera_seen'],
                                ctx['kind'], agreement, None)

    original = choose(ctx['native'], ctx['agreement'])
    conflict = np.zeros_like(in_A)
    conflict[ctx['verts']] = original['conflict']
    axes = dict(all=np.ones_like(in_A), in_A=in_A, single_A=single,
                overlap=overlap, conflict=conflict, core_U=core_U)
    if any(arm.split('/')[0] in CORE_POOLS for arm in arms):
        region_has_core = np.bincount(ctx['aa'][core], minlength=ctx['a_count']) > 0
        has_core = np.zeros_like(in_A)
        has_core[ctx['ids'][region_has_core[ctx['aa']]]] = True
        axes.update(single_A_with_U=single & has_core, single_A_without_U=single & ~has_core)
    outside = dict(outside_A=ctx['visible'] & ~in_A, grey=~ctx['visible'])
    counts = {'point_v4': score_labels(original_pred, truth, axes | outside)}
    v3 = json.loads((V3/'teacher-metrics/train'/f'{scene}.json').read_bytes())['counts']
    counts['V3'] = {n: {'all': v3[n]} for n in VOCABS}
    for n in VOCABS:
        np.testing.assert_array_equal(counts['V3'][n]['all'][0], counts['point_v4'][n]['all'][0])

    pools = {arm.split('/')[0] for arm in arms}
    weighted = camera_inputs(scene, ctx, banks, normals, chunk) if 'camera_quality' in pools else None
    features, native, p, o, decisions, audit, activity, member_predictions = prototype_inputs(
        ctx, banks, source, weighted, chunk, joint, pools, core, truth if audit_core else None,
        score_memberships=score_memberships)
    if score_memberships:
        member_truth = {n: truth[n][ctx['ids']] for n in VOCABS}
        member_axes = dict(A_memberships=np.ones(len(core), bool), U_memberships=core,
                           A_other_memberships=~core)
        previous = score_labels(member_predictions.pop('point_v4'), member_truth, member_axes)
        for n in VOCABS:
            counts['point_v4'][n].update(previous[n])
        counts.update({name: score_labels(pred, member_truth, member_axes)
                       for name, pred in member_predictions.items()})
    del weighted, banks
    choice = {'compatible_mean': original, 'winner': original}
    modes = {arm.split('/')[1] for arm in arms}
    if modes.intersection(('pooled_consensus', 'overlap_only')):
        choice['pooled_consensus'] = choose(native[ctx['aa']], ctx['agreement'])
    if 'local_evidence' in modes:
        extra = overlap_agreement(ctx, p, o, source[0], source[1], overlap, chunk)
        choice['local_evidence'] = choose(native[ctx['aa']], extra)

    single_rows = np.flatnonzero(single[ctx['ids']])
    single_rows = single_rows[~original['unresolved'][np.searchsorted(ctx['verts'], ctx['ids'][single_rows])]]
    single_ids = ctx['ids'][single_rows]
    for pool in sorted(pools):
        feature = features[pool]
        pool_pred = readout(joint, feature)
        if score_memberships:
            pool_memberships = score_labels({n: pool_pred[n][ctx['aa']] for n in VOCABS},
                                            member_truth, member_axes)
        unique = {n: pred.copy() for n, pred in original_pred.items()}
        for n in VOCABS:
            unique[n][single_ids] = pool_pred[n][ctx['aa'][single_rows]]
        for arm in (a for a in arms if a.startswith(pool+'/')):
            rule = arm.split('/')[1]
            single_base = original_pred if rule == 'overlap_only' else unique
            pred = {n: value.copy() for n, value in single_base.items()}
            if rule != 'fixed':
                chooser = choice['pooled_consensus' if rule == 'overlap_only' else rule]
                overlap_ids, vectors = overlap_vectors(
                    ctx, feature, chooser, source[2], overlap, rule == 'winner', chunk)
                scores = readout(joint, vectors)
                for n in VOCABS:
                    pred[n][overlap_ids] = scores[n]
            for n in VOCABS:
                for area in outside.values():
                    np.testing.assert_array_equal(pred[n][area], original_pred[n][area])
            counts[arm] = score_labels(pred, truth, axes)
            if score_memberships:
                for n in VOCABS:
                    counts[arm][n].update(pool_memberships[n])
            if arm in deploy:
                completed_field = baseline.clone()
                if rule != 'overlap_only':
                    completed_field[single_ids] = feature[ctx['aa'][single_rows]]
                if rule != 'fixed':
                    completed_field[overlap_ids] = vectors
                apply_gray_completion(ctx, normals, completed_field, archive)
                deployed = readout(joint, completed_field)
                for n in VOCABS:
                    np.testing.assert_array_equal(deployed[n][outside['outside_A']], pred[n][outside['outside_A']])
                    deployed[n][ctx['visible']] = pred[n][ctx['visible']]
                counts[arm+'+gray_replay'] = score_labels(deployed, truth, axes | outside)
                del completed_field
    stats = {k: int(v.sum()) for k, v in (axes | outside).items()}
    stats['regions'] = ctx['a_count']
    if score_memberships:
        stats['A_memberships'] = len(ctx['ids'])
    stats['original_unresolved'] = int(original['unresolved'].sum())
    if activity:
        stats['soft_weight_changes'] = activity
        stats['soft_weight_change_columns'] = ['odise_up', 'odise_down']
    if any(pool in CORE_POOLS for pool in pools):
        stats['core_selection_columns'] = ['eligible', 'odise', 'lseg', 'margin_above_0.03']
        stats['core_selection_core'], stats['core_selection_noncore'] = decisions
        stats['regions_with_core'] = int(region_has_core.sum())
        if audit:
            stats['teacher_audit_columns'] = [
                'two_teachers_disagree', 'lseg_correct', 'odise_correct', 'hard_correct',
                'hard_correct_when_only_lseg_correct', 'hard_correct_when_only_odise_correct']
            stats['teacher_audit'] = {n: row.tolist() for n, row in audit.items()}
    for rule in choice:
        stats[rule+'_unresolved'] = int(choice[rule]['unresolved'].sum())
    stats['outside_predictions_identical'] = True
    return counts, stats


def cohort(path, cache, mode, count, discovery, seed, previous=()):
    train = {s for s in split_lists()['train'] if (V3/'teacher-metrics/train'/f'{s}.json').is_file()
             and (V3/'geometry/train'/f'{s}.npz').is_file()}
    if mode == 'discovery':
        scenes = sorted(p.parent.name for p in (cache/'evidence').glob('*/capture.json')
                        if p.parent.name in train and json.loads(p.read_bytes())['split'] == 'train')
        return scenes
    excluded = {s.split('_')[0] for s in discovery['scenes']}
    for report in previous:
        excluded.update(s.split('_')[0] for s in report['scenes'])
    # Sample by scene hash without accessing the room's annotations or metrics.
    valid_rooms = sorted(train, key=lambda s: sha256(f'{seed}/{s}'.encode()).digest())
    scenes = {}
    for scene in valid_rooms:
        room = scene.split('_')[0]
        if room not in excluded:
            scenes.setdefault(room, scene)
        if len(scenes) == count:
            break
    if len(scenes) != count:
        raise ValueError(f'Insufficient independent rooms for {path}')
    return list(scenes.values())


def report_metrics(report, groups):
    results = {}
    rows = list(report['by_scene'].values())
    for a, data in rows[0]['counts'].items():
        results[a] = {}
        for n in VOCABS:
            values = {}
            for area in data[n]:
                summed = np.asarray([r['counts'][a][n][area] for r in rows]).sum(0)
                values[area] = {g: metrics(summed, mask) for g, mask in groups[n].items()}
            results[a][n] = values
    return results


def selection(report):
    def margin(arm):
        weights = ('mIoU', 'mAcc')
        values = report['metrics']
        diffs = [values[arm][n]['all']['all'][metric] -
                 max(values[rival][n]['all']['all'][metric] for rival in ('V3', 'point_v4'))
                 for n in VOCABS for metric in weights]
        return min(diffs), sum(diffs)

    first = max((f'{p}/fixed' for p in POOLS), key=margin)
    best_for_pool = max((f'{first.split("/")[0]}/{r}' for r in RULES), key=margin)
    best_joint = max(report['arms'], key=margin)
    primary_pool = best_joint.split('/')[0]
    holdout = list(dict.fromkeys(
        [first, best_for_pool, 'point_mean/fixed', 'point_mean/pooled_consensus']
        + [f'{primary_pool}/{r}' for r in RULES]))
    return dict(best_isolated_pool=first, best_overlap_for_isolated_pool=best_for_pool,
                primary=best_joint, confirm=holdout,
                criterion='maximize the smallest improvement over both baselines across 20/200 mIoU and mAcc; break ties by summed improvement')


def select_soft_weights(report):
    reference = report['metrics']['unit_mean/fixed']

    def gains(arm):
        values = report['metrics'][arm]
        return [values[n]['all']['all'][m]-reference[n]['all']['all'][m]
                for m in ('mIoU', 'mAcc') for n in VOCABS]

    def rank(arm):
        iou20, iou200, acc20, acc200 = gains(arm)
        return min(iou20, iou200), min(acc20, acc200), iou20+iou200, acc20+acc200

    candidates = [f'{name}/fixed' for name in SOFT_GRID]
    ordered = sorted(candidates, key=rank, reverse=True)
    primary = ordered[0]
    # Preselect one fine-grained alternative to expose a tradeoff in the new rooms.
    fine = max(candidates, key=lambda arm: (gains(arm)[1], gains(arm)[0]))
    confirm = list(dict.fromkeys([*(f'{p}/fixed' for p in SOFT_CONTROLS), primary, fine]))
    return dict(primary=primary, fine_preferred=fine, confirm=confirm, ranked=ordered,
                criterion='maximize the smaller 20/200 mIoU gain against calibrated pooling, then the smaller mAcc gain')


def paired(report, groups):
    arms = [a for a, scores in report['metrics'].items()
            if a not in ('V3', 'point_v4') and all('all' in scores[n] for n in VOCABS)]
    rows = list(report['by_scene'].values())
    random = np.random.default_rng(11626)
    samples = random.integers(len(rows), size=(2000, len(rows)))
    result = {}
    for arm in arms:
        result[arm] = {}
        rivals = ('point_v4', 'V3')
        if report.get('soft_tuning'):
            rivals += ('unit_mean/fixed', 'plain_sum/fixed', 'teacher_equal/fixed', 'core_soft/fixed')
        for rival in rivals:
            if arm == rival:
                continue
            against = {}
            for n in VOCABS:
                a = np.array([row['counts'][arm][n]['all'] for row in rows])
                b = np.array([row['counts'][rival][n]['all'] for row in rows])
                have = groups[n]['all']

                def estimate(x):
                    gt, pred, tp, _ = np.moveaxis(x.reshape(-1, 4, x.shape[-1]), 1, 0)
                    present = (gt > 0) & have
                    iou = np.divide(tp, gt+pred-tp, out=np.zeros_like(tp, dtype=float), where=present)
                    acc = np.divide(tp, gt, out=np.zeros_like(tp, dtype=float), where=present)
                    count = np.maximum(present.sum(1), 1)
                    return np.stack((100*iou.sum(1)/count, 100*acc.sum(1)/count), axis=-1)

                diff = estimate(a[samples].sum(1)) - estimate(b[samples].sum(1))
                overall = estimate(a.sum(0))[0] - estimate(b.sum(0))[0]
                wins = (estimate(a)-estimate(b)>0).sum(0)
                against[n] = {m: dict(delta=float(overall[i]), scene_wins=int(wins[i]),
                                      bootstrap95=np.percentile(diff[:, i], (2.5, 97.5)).tolist())
                              for i, m in enumerate(('mIoU', 'mAcc'))}
            result[arm][rival] = against
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--discovery', type=Path)
    experiments = p.add_mutually_exclusive_group()
    experiments.add_argument('--core-selection', action='store_true',
                             help='Compare per-point teacher selection against U, holding overlap fixed')
    experiments.add_argument('--soft-tuning', action='store_true',
                             help='Tune U-based soft fusion while keeping overlap and completion fixed')
    experiments.add_argument('--stage-replay', type=Path,
                             help='Replay single-A and intersection stages on the exact rooms in a saved report')
    p.add_argument('--count', type=int, default=12)
    args = p.parse_args()
    if args.discovery and args.stage_replay:
        p.error('--stage-replay uses its own completed reference report')
    mode = 'stage_replay' if args.stage_replay else 'confirmation' if args.discovery else 'discovery'
    discovery = json.loads(args.discovery.read_bytes()) if args.discovery else None
    replay = json.loads(args.stage_replay.read_bytes()) if args.stage_replay else None
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    seed = SEED
    prior_names = ()
    if args.core_selection and discovery:
        seed = CORE_SEED
        prior_names = ('v4-A-pooling-confirmation-train12.json',)
    if args.soft_tuning and discovery:
        seed = SOFT_SEED
        prior_names = ('v4-A-pooling-confirmation-train12.json', 'v4-A-core-teacher-choice-independent8.json')
    prior_paths = (args.out.parent/name for name in prior_names)
    prior = [json.loads(path.read_bytes()) for path in prior_paths if path.is_file()]
    if replay:
        scenes = replay['scenes']
        if set(scenes) != replay['by_scene'].keys() or not set(scenes) <= set(split_lists()['train']):
            p.error('--stage-replay requires a complete official training split report')
        seed = replay['seed']
    else:
        scenes = cohort(args.out, args.cache, mode, args.count, discovery, seed, previous=prior)
    fixed = [f'{p}/fixed' for p in POOLS]
    if replay:
        tuned = replay['selection']['primary'].split('/')[0]
        if tuned not in SOFT_GRID:
            p.error('--stage-replay requires a completed U soft-weight report')
        arms = [f'{pool}/{rule}' for pool in ('unit_mean', tuned)
                for rule in ('fixed', 'overlap_only', 'pooled_consensus')]
    elif args.soft_tuning:
        arms = discovery['selection']['confirm'] if discovery else [f'{p}/fixed' for p in (*SOFT_CONTROLS, *SOFT_GRID)]
    elif args.core_selection:
        arms = [f'{p}/fixed' for p in ('unit_mean', *CORE_POOLS)]
    elif discovery:
        arms = list(dict.fromkeys([*discovery['selection']['confirm'], *fixed]))
    else:
        arms = [f'{p}/{r}' for p in POOLS for r in RULES]
    if args.out.exists():
        report = json.loads(args.out.read_bytes())
        assert report['scenes'] == scenes and report['arms'] == arms, 'Existing report used another design'
    else:
        report = dict(scenes=scenes, mode=mode, seed=seed, split='ScanNet official train only',
                      arms=arms, by_scene={}, outside='same final point features as the selected V4, including grey points',
                      discovery=str(args.discovery) if args.discovery else None,
                      core_selection=args.core_selection, soft_tuning=args.soft_tuning)
        if replay:
            report['stage_reference'] = str(args.stage_replay)
        if args.soft_tuning:
            report['soft_settings'] = {name: SOFT_GRID[name] for name in SOFT_GRID if f'{name}/fixed' in arms}
        save_json(args.out, report)
    if report.get('paired'):
        return
    groups = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz', allow_pickle=False) as bank:
        groups['200'].update({g: bank[g] for g in ('head', 'common', 'tail')})
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    models = (load_frozen_model(), visual_encoder(Path('weights').resolve())) if discovery or replay else None
    maps, thermal = label_maps(), ThermalGuard()
    for scene in scenes:
        if scene in report['by_scene']:
            continue
        started = monotonic()
        with tempfile.TemporaryDirectory(prefix=f'v4-A-pool-{scene}-', dir=V4/'staging') as tmp:
            work = Path(tmp) if models else args.cache
            if models:
                net, transform = models[0]
                encoder = models[1]
                capture(scene, work, net.cuda(), transform, encoder.cuda(), thermal,
                        reference_geometry=V3/'geometry/train'/f'{scene}.npz', frame_batch=4, prefetch_io=True)
                net.cpu()
                encoder.cpu()
                torch.cuda.empty_cache()
            for chunk in (CHUNK, 2048, 1024):
                try:
                    deploy = discovery['selection']['primary'] if discovery and not (
                        args.core_selection or args.soft_tuning) else None
                    if replay:
                        deploy = 'unit_mean/pooled_consensus'
                    counts, stats = run(scene, work, joint, maps, arms, chunk, deployment_arm=deploy,
                                        audit_core=args.core_selection and discovery is not None)
                    break
                except torch.cuda.OutOfMemoryError:
                    if chunk == 1024:
                        raise
                    print(f'{scene}: CUDA retry with smaller semantic blocks', flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        if replay:
            references = ('V3', 'point_v4', 'unit_mean/fixed', f'{tuned}/fixed')
            stats['stage_reference_counts_l1'] = {
                arm: {n: int(np.abs(np.asarray(counts[arm][n]['all']) -
                                    replay['by_scene'][scene]['counts'][arm][n]['all']).sum())
                      for n in VOCABS} for arm in references}
        report['by_scene'][scene] = dict(counts=counts, stats=stats, seconds=monotonic()-started)
        report['metrics'] = report_metrics(report, groups)
        if replay:
            preview = ('point_v4', 'unit_mean/fixed', 'unit_mean/overlap_only', 'unit_mean/pooled_consensus')
        elif args.soft_tuning:
            best = discovery['selection']['primary'] if discovery else select_soft_weights(report)['primary']
            preview = ('unit_mean/fixed', 'plain_sum/fixed', 'core_soft/fixed', best)
        elif args.core_selection:
            preview = ('V3', 'point_v4', 'unit_mean/fixed', 'core_hard/fixed', 'core_soft/fixed')
        else:
            preview = ('V3', 'point_v4', discovery['selection']['primary'] if discovery else 'point_mean/pooled_consensus')
        save_json(args.out, report)
        print(len(report['by_scene']), '/', len(scenes), scene, round(monotonic()-started, 1), {
            a: [round(report['metrics'][a][n]['all']['all']['mIoU'], 3) for n in VOCABS]
            for a in preview}, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if replay:
        report['selection'] = dict(primary='unit_mean/pooled_consensus', confirm=arms,
                                   criterion='stage attribution with fixed membership and completion')
    elif args.soft_tuning:
        report['selection'] = discovery['selection'] if discovery else select_soft_weights(report)
    elif args.core_selection:
        report['selection'] = dict(primary='core_hard/fixed', confirm=arms,
                                   criterion='predeclared hard choice versus calibrated unit pooling')
    else:
        report['selection'] = discovery['selection'] if discovery else selection(report)
    report['paired'] = paired(report, groups)
    save_json(args.out, report)
    print(report['selection'], flush=True)


if __name__ == '__main__':
    main()
