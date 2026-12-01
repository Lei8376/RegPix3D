"""Factorial ScanNet train pilot for fixed V4 regions and pointwise semantics."""

import argparse
import gc
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.nn.functional import normalize

import prepare_v4_evidence_stream as evidence_stream
from complete_sonata_v2_visibility import surface_completion
from evaluate_f3d_semantic_visibility import Completion, JointCalibration
from evaluate_f3d_calibrated_weights import COARSE, FINE
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_point_or_b import choose_consensus, per_camera_observations, point_field, prepare_point_context
from evaluate_v4_point_semantics import sum_region_observations
from evaluate_v4_threshold_sweep import load_scene
from evaluate_v4_view_semantics import V3, V4, VOCABS, readout
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from sonata_full_data import ThermalGuard, save_json
from sonata_teacher_readout import confusion, label_maps, metrics, train_ground_truth
from sweep_v4_point_confidence_weights import projection_carriers
from v4_view_semantics import calibrated_semantics


SHARED_LOW_CONFIDENCE = .37


def set_shared_low_confidence(ctx, archive, value=SHARED_LOW_CONFIDENCE):
    low = ~ctx['all_a'] | ~ctx['visible']
    archive['confidence'][low] = value


def capture_scene(scene, work, known, model, encoder, thermal, frame_batch):
    weak = Completion(known, {'15cm': .15}, accumulator_device='cpu')
    frame_inputs = evidence_stream.frame_inputs

    def collect(*args, **kwargs):
        return frame_inputs(*args, **kwargs, depth_hook=weak.observe)

    evidence_stream.frame_inputs = collect
    try:
        evidence_stream.capture(scene, work, *model, encoder, thermal, frame_batch=frame_batch, prefetch_io=True,
                                reference_geometry=V3/'geometry/train'/f'{scene}.npz')
    finally:
        evidence_stream.frame_inputs = frame_inputs
    return weak


def prepare_scene(scene, work, joint, bank_device, *, keep_pixel_concentration=False, keep_camera_features=False):
    evidence, meta, xyz, frames, _, seen = load_scene(work/'evidence', scene, dict(anchor_seed=374, anchors=1))
    anchors = SceneAnchors(evidence, xyz, frames, indexed=True, indexed_proposals=True,
                          bank_device=bank_device, prefetch_io=True)
    regions, _ = anchors.schedule(first_only=False)
    points = region_arrays(regions, anchors, False, seen)
    prepared = (meta, frames, points, anchors.point_masks)
    geometry = (xyz, anchors.graph)
    pixel_stats = anchors.banks[2:]
    if keep_camera_features:
        camera_features = anchors.banks[1]
    if keep_pixel_concentration:
        concentration = pixel_stats[0].norm(dim=1).cpu().numpy()
    del anchors, regions
    torch.cuda.empty_cache()
    context = prepare_point_context(scene, work, evidence, joint, prepared=prepared,
                                    geometry=geometry, pixel_stats=pixel_stats)
    if keep_pixel_concentration:
        context['pixel_concentration'] = concentration
    if keep_camera_features:
        context['camera_features'] = camera_features
        context['camera_have'] = pixel_stats[1]
    return context


def point_variants(ctx, joint, chunk, *, region_share=.35, direct_weights=None, direct_queries=None,
                   direct_hint=None, region_hint=None, shared_low_confidence=SHARED_LOW_CONFIDENCE,
                   keep_base=True, fill_grey=True):
    vertices = ctx['verts']
    selection = choose_consensus(ctx['ids'], vertices, ctx['native'], ctx['camera_seen'],
                                 ctx['kind'], ctx['agreement'], None)
    selected = per_camera_observations(vertices, ctx['ids'], selection['keep'], ctx['observation'],
                                       ctx['camera'], len(ctx['xyz']))
    base, archive, _, _ = point_field(ctx, joint, consensus=(selection,selected), fill_grey=fill_grey)
    selected_count = np.bincount(selected[0], weights=selected[2], minlength=len(vertices))
    source = ctx['source']
    raw = torch.zeros((len(base), source.shape[1]), device=source.device)
    hits = np.zeros(len(base), np.int32)
    mass = hits if direct_weights is None else np.zeros(len(base), np.float32)
    offset = 0
    for frame in ctx['frames']:
        owner = frame.query if direct_queries is None else direct_queries[frame.name]
        valid = owner >= 0
        ids = frame.ids[valid]
        query = owner[valid] + offset
        weights = None if direct_weights is None else direct_weights[frame.name][valid]
        for start in range(0, len(ids), chunk):
            part = slice(start, start+chunk)
            values = source[query[part]]
            if weights is not None:
                values = values * torch.as_tensor(weights[part], device=raw.device)[:, None]
            raw.index_add_(0, torch.as_tensor(ids[part], device=raw.device, dtype=torch.long), values)
        hits[ids] += 1
        if weights is not None:
            mass[ids] += weights
        offset += len(frame.masks)
    if direct_hint is not None:
        hinted, queries = direct_hint
        if not (hits[hinted]>0).all():
            raise ValueError('A semantic hint must have a direct ODISE observation')
        for start in range(0, len(hinted), chunk):
            part = slice(start,start+chunk)
            ids = hinted[part]
            weight = torch.as_tensor(mass[ids],device=raw.device,dtype=raw.dtype)[:,None]
            raw[ids] = .50*raw[ids] + .50*weight*source[queries[part]]

    resolved = ~selection['unresolved']
    region_support = resolved & (selected_count > 0)
    mix_ids = vertices[region_support & (hits[vertices] > 0)]
    have_region = np.zeros(len(base), bool)
    have_region[vertices[region_support]] = True
    fallback_ids = np.flatnonzero(ctx['visible'] & (hits > 0) & ~have_region)
    for start in range(0, len(vertices), chunk):
        end = min(start+chunk, len(vertices))
        sl = slice(start, end)
        ids = vertices[sl]
        obs = sum_region_observations(source, selected, start, end)
        clip, native = (normalize(x, dim=1) for x in obs.split((768, 256), 1))
        local, coarse, fine = joint.terms(ctx['pixel'][ids], clip, native,
                                          torch.ones(len(ids), dtype=torch.bool, device=base.device))
        base[ids[resolved[sl]]] = (local + COARSE * coarse + FINE * fine)[resolved[sl]]

    combined = base.clone() if keep_base else base
    region_index = None
    if region_hint is not None:
        hinted, prototypes = region_hint
        region_index = np.full(len(base),-1,np.int32)
        region_index[hinted] = np.arange(len(hinted),dtype=np.int32)
    for start in range(0, len(vertices), chunk):
        end = min(start+chunk, len(vertices))
        sl = slice(start, end)
        ids = vertices[sl]
        use = region_support[sl] & (hits[ids] > 0)
        if use.any():
            ids = ids[use]
            region = sum_region_observations(source, selected, start, end)[use]
            region /= torch.as_tensor(selected_count[sl][use], dtype=torch.float32, device=base.device)[:, None]
            if region_index is not None:
                lookup = region_index[ids]
                replace = lookup >= 0
                region[replace] = prototypes[lookup[replace]]
            direct = raw[ids] / torch.as_tensor(mass[ids], dtype=torch.float32, device=base.device)[:, None]
            combined[ids] = calibrated_semantics(joint, ctx['pixel'][ids],
                                                 region_share * region + (1 - region_share) * direct)
    for start in range(0, len(fallback_ids), chunk):
        ids = fallback_ids[start:start+chunk]
        combined[ids] = calibrated_semantics(joint, ctx['pixel'][ids], raw[ids])
    if shared_low_confidence is not None:
        set_shared_low_confidence(ctx, archive, shared_low_confidence)
    return base, combined, archive, mix_ids, fallback_ids


def local_surface_graph(xyz, normal, edges, owner):
    a, b = edges.T
    length = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    alignment = np.abs(np.einsum('ij,ij->i', normal[a], normal[b]))
    same_region = (owner[a] < 0) | (owner[b] < 0) | (owner[a] == owner[b])
    take = (length <= .025) & (alignment >= .92) & same_region
    a, b = a[take], b[take]
    return csr_matrix((np.ones(2*len(a), bool), (np.r_[a,b], np.r_[b,a])), shape=(len(xyz),len(xyz)))


def connected_donors(ctx, normal, edges, owner, trace):
    graph = local_surface_graph(ctx['xyz'], normal, edges, owner)
    for targets, sources in trace:
        if not len(targets):
            continue
        points, rows = np.unique(targets, return_inverse=True)
        one = graph[points]
        two = one @ graph
        paths = one + two + two @ graph
        connected = np.asarray(paths[rows, sources]).ravel().astype(bool)
        yield targets[connected], sources[connected]


def connected_values(field, pixel, donor_pairs, chunk):
    nonempty = [(targets, sources) for targets, sources in donor_pairs if len(targets)]
    if not nonempty:
        return np.empty(0, np.int32), field[:0], pixel[:0]
    points, slots, count = np.unique(np.concatenate([p for p, _ in nonempty]), return_inverse=True, return_counts=True)
    sources = np.concatenate([s for _, s in nonempty])
    supported = count >= 3
    vectors = field.new_zeros((len(points), field.shape[1]))
    lseg = pixel.new_zeros((len(points), pixel.shape[1]))
    for start in range(0, len(slots), chunk):
        sl = slice(start, start+chunk)
        dst = torch.as_tensor(slots[sl], dtype=torch.long, device=field.device)
        vectors.index_add_(0, dst, field[sources[sl]])
        lseg.index_add_(0, dst, pixel[sources[sl]])
    return points[supported], vectors[supported] / torch.as_tensor(count[supported], device=field.device)[:,None], lseg[supported]


def surface_variants(ctx, field, archive, normals, edges, weak, joint, chunk):
    owner = archive['group'].copy()
    owner[archive['unresolved'] | archive['semantic_conflict']] = -1
    seeds = np.flatnonzero(ctx['visible'] & (archive['confidence'] >= .65) & (owner >= 0))
    targets = np.flatnonzero(~ctx['visible'])
    trace = []
    if len(seeds):
        surface, plain = surface_completion(ctx['xyz'], normals, owner, targets, seeds, field[seeds], donor_trace=trace)
    else:
        surface, plain = targets[:0], field[:0]
    normals = normals.astype(np.float32)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    points, vectors, donor_pixel = connected_values(field, ctx['pixel'],
                                                    connected_donors(ctx, normals, edges, owner, trace), chunk)
    # Grey points retain the original V4 fallback on disagreement or absent surface support.
    eligible = weak.eligible_rows('15cm', 1)
    rows = weak.lookup[points]
    have_weak = np.isin(rows, eligible, assume_unique=True)
    keep = np.ones(len(points), bool)
    local = np.flatnonzero(have_weak)
    for start in range(0, len(local), chunk):
        ids = local[start:start+chunk]
        f = weak.sum['15cm'][rows[ids]].to(field.device)
        keep[ids] = ((normalize(f, dim=1) * normalize(donor_pixel[ids], dim=1)).sum(1) >= .75).cpu().numpy()
    return (surface, readout(joint, plain)), (points, readout(joint, vectors)), (
        points[keep], readout(joint, vectors[keep])), dict(surface=len(surface), connected=len(points),
        connected_with_weak=int(have_weak.sum()), weak_veto=int((~keep).sum()), accepted=int(keep.sum()))


def patch_labels(base, replacement, use):
    result = {n: base[n].copy() for n in VOCABS}
    for n in VOCABS:
        result[n][use] = replacement[n]
    return result


def run_scene(scene, models, encoder, joint, thermal, bank_device, frame_batch, chunk, truth):
    with np.load(V4/'targets'/scene/'new-meta.npz', allow_pickle=False) as z:
        known, normals, edges = ~z['unobserved'], z['normal'], z['edges']
    net, transform = models
    with tempfile.TemporaryDirectory(dir=V4/'staging', prefix='v4-point-surface-') as stage:
        weak = capture_scene(scene, Path(stage), known, (net.cuda(), transform), encoder.cuda(), thermal, frame_batch)
        net.cpu()
        encoder.cpu()
        torch.cuda.empty_cache()
        ctx = prepare_scene(scene, Path(stage), joint, bank_device)
        np.testing.assert_array_equal(ctx['visible'], known)
        base, both, archive, mix, fallback = point_variants(ctx, joint, chunk)
    carrier = projection_carriers(ctx['xyz'], ctx['graph'], known)
    grey = np.flatnonzero(~known)
    base[grey] = base[carrier[grey]]
    both[grey] = both[carrier[grey]]
    pred0, pred1 = readout(joint, base), readout(joint, both)
    mix_mask, fallback_mask = np.zeros(len(known),bool), np.zeros(len(known),bool)
    mix_mask[mix], fallback_mask[fallback] = True, True
    pick_mix, pick_fallback = mix_mask[carrier], fallback_mask[carrier]
    assert not (pick_mix & pick_fallback).any()
    high = known & (archive['confidence'] >= .65)
    axes = dict(visible=known, mix=mix_mask, fallback=fallback_mask,
                fallback_no_A=fallback_mask & ~ctx['all_a'], fallback_in_A=fallback_mask & ctx['all_a'],
                C=high, visible_not_C=known & ~high, grey=~known)
    pred = {'base': pred0, 'mix_only': patch_labels(pred0, {n:pred1[n][pick_mix] for n in VOCABS}, pick_mix),
            'fallback_only': patch_labels(pred0, {n:pred1[n][pick_fallback] for n in VOCABS}, pick_fallback),
            'both_odise': pred1}
    counts = {n:dict(mix=int((truth[n][mix] >= 0).sum()), fallback=int((truth[n][fallback] >= 0).sum())) for n in VOCABS}
    plain, connected, verified, surface = surface_variants(ctx, both, archive, normals, edges, weak, joint, chunk)
    base_plain, _, base_verified, _ = surface_variants(ctx, base, archive, normals, edges, weak, joint, chunk)
    for name, p, (ids, labels) in (
        ('base_surface', pred0, base_plain), ('base_verified_surface', pred0, base_verified),
        ('both_surface', pred1, plain), ('both_mesh_surface', pred1, connected),
        ('both_verified_surface', pred1, verified),
    ):
        assert not known[ids].any()
        pred[name] = patch_labels(p, labels, ids)
    axes['surface_verified'] = np.isin(np.arange(len(known)), verified[0])
    domains = {}
    for arm, labels in pred.items():
        domains[arm] = {n:{k:np.stack(confusion(labels[n][mask], truth[n][mask], int(n)))
                           for k,mask in axes.items()} for n in VOCABS}
    stats = dict(mix=int(len(mix)), fallback=int(len(fallback)),
                 fallback_no_A=int(axes['fallback_no_A'].sum()), grey=int(len(grey)), labels=counts,
                 **surface)
    counts = {arm:{n:np.stack(confusion(labels[n], truth[n], int(n))) for n in VOCABS} for arm, labels in pred.items()}
    return counts, domains, stats


def refresh(report, groups):
    def summary(available, key):
        totals = {a:{n:np.sum([np.asarray(s['counts'][a][n]) for s in available], axis=0)
                     for n in VOCABS} for a in available[0]['counts']}
        report.setdefault('metrics', {})[key] = {a:{n:{g:metrics(row, mask) for g,mask in groups[n].items()}
                    for n,row in panel.items()} for a,panel in totals.items()}

    by_scene = report['by_scene']
    summary(list(by_scene.values()), 'all')
    for name, scenes in report['cohorts'].items():
        available = [by_scene[s] for s in scenes if s in by_scene]
        if available:
            summary(available, name)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frame-batch', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    root = V4/'teacher-metrics'
    references = {k:json.loads((root/f'v3-mechanism-transfer-{k}.json').read_bytes())
                  for k in ('diagnostic','confirmation')}
    cohorts = {k:d['scenes'] for k,d in references.items()}
    assert not set(cohorts['diagnostic']) & set(cohorts['confirmation'])
    report = dict(split='official train', cohorts=cohorts, by_scene={})
    if args.out.exists():
        report = json.loads(args.out.read_bytes())
        if report['cohorts'] != cohorts:
            raise RuntimeError('Cannot resume a different ablation cohort')
    groups = {n:{'all':np.ones(int(n),bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz', allow_pickle=False) as z:
        groups['200'].update({g:z[g] for g in ('head','common','tail')})
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    maps, thermal = label_maps(), ThermalGuard()
    models, encoder = load_frozen_model(), visual_encoder(Path('weights').resolve())
    for k, scenes in cohorts.items():
        for scene in scenes:
            if scene in report['by_scene']:
                continue
            start = monotonic()
            truth, _ = train_ground_truth(scene, V3/'geometry', maps)
            for device, frames, chunk in (('cuda',args.frame_batch,4096), ('cpu',max(1,args.frame_batch//2),2048),
                                          ('cpu',1,1024)):
                try:
                    counts, domains, stats = run_scene(scene, models, encoder, joint, thermal, device, frames, chunk, truth)
                    break
                except torch.cuda.OutOfMemoryError:
                    if frames == 1 and chunk == 1024:
                        raise
                    print(scene, 'CUDA OOM, retrying with smaller chunks and CPU indexing', flush=True)
                models[0].cpu()
                encoder.cpu()
                gc.collect()
                torch.cuda.empty_cache()
            expected = references[k]['by_scene'][scene]['counts']
            for a, old in (('base','base'), ('both_odise','direct_ODISE')):
                for n in VOCABS:
                    np.testing.assert_array_equal(counts[a][n], expected[old][n],
                                                  err_msg=f'{scene} {a} {n} archived scores')
            counts['V3'] = {n:np.asarray(v) for n,v in expected['V3'].items()}
            report['by_scene'][scene] = dict(
                stats=stats, seconds=monotonic()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                counts={a:{n:v.tolist() for n,v in row.items()} for a,row in counts.items()},
                domains={a:{n:{k:v.tolist() for k,v in row.items()} for n,row in p.items()} for a,p in domains.items()})
            refresh(report, groups)
            save_json(args.out, report)
            print(scene, len(report['by_scene']), stats, f'{monotonic()-start:.1f}s',
                  {a:[round(p[n]['all']['mIoU'],3) for n in VOCABS] for a,p in report['metrics']['all'].items()},
                  flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == '__main__':
    main()
