"""V7 region pooling, fallback semantics, and confidence generation for training targets."""

from time import monotonic

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn.functional import normalize

from evaluate_v4_A_pool_and_overlap import CHUNK, overlap_vectors, prototype_inputs
from evaluate_v4_A_prototype_pooling import point_sources
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_odise_point_and_surface import local_surface_graph, point_variants
from evaluate_v4_outside_A_semantics import apply_gray_completion
from evaluate_v4_point_or_b import choose_consensus, prepare_point_context
from evaluate_v4_threshold_sweep import load_scene
from prepare_v4_confidence_targets import write_array
from project_paths import V3_ROOT as V3
from sonata_full_data import persist_field, save_json, save_npz
from v4_outside_A_decay import apply_A_decay
from v4_overlap_confidence import overlap_confidence

POOLED_RECIPE = 'v4-pooled-compatible-gray-decay15-confidence-v1'
INTERSECTION_POOL = 'soft_m0.03_up2_down1'
CONFIDENCE_ADJUSTMENT = .20


def load_selected_semantics(scene, cache, joint, *, return_evidence=False, chunk=CHUNK,
                            geometry_root=V3, compact=False, audit_path=None,
                            full_projection_match=False, keep_point_values=False, source_probe=None,
                            scheduled=None, region_gain=None, completion_probe=None, comparison_pools=(),
                            confidence_only=False):
    if scheduled is not None and (audit_path is not None or full_projection_match):
        raise ValueError('Precomputed regions cannot be scheduled a second time')
    if scheduled is None:
        evidence, meta, xyz, frames, _, seen = load_scene(
            cache/'evidence', scene, dict(anchor_seed=374, anchors=1))
        idx = SceneAnchors(evidence, xyz, frames, indexed=True, indexed_proposals=True,
                           bank_device='cpu', prefetch_io=True,
                           bank_file=cache/'camera-banks.f16' if compact else None)
        trace = [] if audit_path is not None else None
        regions, _ = idx.schedule(first_only=False, trace=trace, full_projection_match=full_projection_match)
    else:
        idx, meta, seen, regions = scheduled
        evidence, xyz, frames = cache/'evidence'/scene, idx.xyz, idx.frames
    core = np.concatenate([np.isin(r.points, r.core) for r in regions])
    prepared = (meta, frames, region_arrays(regions, idx, False, seen), idx.point_masks)
    if audit_path is not None:
        arrays = prepared[2].copy()
        arrays['residual'] = np.asarray([r.residual for r in regions], bool)
        arrays['query_camera'] = idx.cameras
        arrays['anchor_entry'] = np.asarray([r.anchor for r in regions], np.int32)
        for name, rows in (('seed', [s for s, _ in trace]), ('strong', [m for _, m in trace]),
                           ('query_points', idx.point_masks)):
            arrays[name] = np.concatenate(rows).astype(np.int32) if rows else np.empty(0, np.int32)
            arrays[name+'_offsets'] = np.r_[0, np.cumsum([len(row) for row in rows])]
        save_npz(audit_path, True, **arrays)
        del arrays, trace
    banks = idx.banks
    ctx = prepare_point_context(scene, cache, evidence, joint, prepared=prepared,
                                geometry=(xyz, idx.graph), pixel_stats=banks[2:])
    pool_banks = (banks[0], banks[1], banks[3])
    if compact:
        if scheduled is None:
            del idx.banks
        pool_banks = None  # This recipe only uses the aggregated point bank.
        del banks, prepared, regions
    if not confidence_only:
        _, field, archive, _, _ = point_variants(ctx, joint, chunk, keep_base=False, fill_grey=False)
        if keep_point_values:
            archive['A_point_ids'] = np.flatnonzero(ctx['all_a'])
            archive['A_point_field'] = field[archive['A_point_ids']].cpu()
    source = point_sources(ctx, joint)
    if source_probe is not None:
        archive['source_probe'] = source_probe(ctx, source)
    if compact:
        del ctx['mapped']
    pools, pool_native, *_ = prototype_inputs(
        ctx, pool_banks, source, None, chunk, joint, {INTERSECTION_POOL, *comparison_pools}, core,
        region_gain=region_gain)
    proto = pools[INTERSECTION_POOL]
    units = normalize(proto, dim=1)
    choice = choose_consensus(ctx['ids'], ctx['verts'], units if compact else units[ctx['aa']],
                              ctx['camera_seen'], ctx['kind'], ctx['agreement'], None,
                              feature_rows=ctx['aa'] if compact else None, batch=chunk)
    count = np.bincount(ctx['ids'], minlength=len(xyz))
    confidence = overlap_confidence(count, ctx['verts'], choice)
    if confidence_only:
        context = {key: ctx[key] for key in ('visible', 'frames', 'ids', 'aa', 'a_count')}
        return xyz, meta, context, confidence
    rows = np.flatnonzero(count[ctx['ids']] == 1)
    for start in range(0, len(rows), chunk):
        part = rows[start:start+chunk]
        field[ctx['ids'][part]] = proto[ctx['aa'][part]]
    overlap, vectors = overlap_vectors(ctx, proto, choice, source[2], count>1, False, chunk)
    field[overlap] = vectors
    direct = source[2] if completion_probe is not None else None
    if compact:
        source = None
        del vectors
        del ctx['pixel'], ctx['native'], ctx['source']
    geometry = 'geometry/train' if meta['split'] == 'train' else 'validation'
    with np.load(geometry_root/geometry/f'{scene}.npz', allow_pickle=False) as geom:
        normals = geom['normal']
        edges = geom['edges'] if 'edges' in geom.files else None
    if edges is None:
        graph = idx.graph.tocoo()
        keep = graph.row<graph.col
        edges = np.stack((graph.row[keep], graph.col[keep]), axis=1)
    _, owner, reliable = apply_gray_completion(ctx, normals, field, archive)
    if completion_probe is not None:
        parts = (ctx, field, direct, proto, count, choice, normals, edges, archive)
        if comparison_pools:
            parts += (pools, pool_native)
        archive['completion_probe'] = completion_probe(*parts)
    archive['pooled_A_confidence'] = confidence
    selected = idx, meta, ctx, field, proto, owner, reliable, normals, edges, source
    return (*selected, archive, choice) if return_evidence else selected


@torch.inference_mode()
def export_scene(scene, evidence, joint, out, *, geometry_root=V3, chunk=4096, compact=False,
                 audit_path=None, full_projection_match=False):
    start = monotonic()
    idx, meta, context, field, prototypes, owner, reliable, normals, edges, _, archive, _ = (
        load_selected_semantics(scene, evidence, joint, return_evidence=True,
                                geometry_root=geometry_root, chunk=chunk, compact=compact,
                                audit_path=audit_path, full_projection_match=full_projection_match))
    if meta['split'] != 'train':
        raise ValueError(f'{scene}: expected official train evidence')
    unit_normals = normalize(torch.as_tensor(normals), dim=1).numpy()
    surface = local_surface_graph(idx.xyz, unit_normals, edges, owner)
    changed = apply_A_decay(field, prototypes, idx.xyz, surface, context['visible'],
                            context['all_a'], owner, reliable)
    confidence = archive['pooled_A_confidence']
    if (field.shape != (len(idx.xyz), 768) or field.dtype != torch.float32
            or any(not bool(torch.isfinite(rows).all() & (rows.norm(dim=1) > 0).all())
                   for rows in field.split(32768)) or len(confidence) != len(idx.xyz)):
        raise ValueError(f'{scene}: invalid pooled V4 features')
    with np.load(geometry_root/'geometry/train'/f'{scene}.npz', allow_pickle=False) as geom:
        np.testing.assert_array_equal(idx.xyz, geom['coord'])
        arrays = {key: geom[key] for key in ('coord', 'color', 'normal')}
    out.mkdir(parents=True, exist_ok=True)
    if compact:
        persist_field(out/'new-f3d.npy', field)
    else:
        write_array(out/'new-f3d.npy', field.cpu().numpy())
    save_npz(out/'new-meta.npz', True, **arrays, confidence=confidence,
             unobserved=~context['visible'], edges=edges.astype(np.int32))
    levels, counts = np.unique(confidence, return_counts=True)
    recipe = POOLED_RECIPE + '-full-matching-pilot' if full_projection_match else POOLED_RECIPE
    record = dict(recipe=recipe, scene=scene, vertices=len(idx.xyz), frames=len(meta['frames']),
                  decay_vertices=len(changed), seconds=monotonic()-start,
                  confidence={f'{level:.2f}': int(n) for level, n in zip(levels, counts, strict=True)})
    save_json(out/'ready.json', record)
    return record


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
