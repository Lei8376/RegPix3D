"""Generate one pooled semantic feature per ScanNet training vertex."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import normalize

from complete_sonata_v2_visibility import surface_completion
from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_A_pool_and_overlap import overlap_vectors, prototype_inputs
from evaluate_v4_A_prototype_pooling import point_sources
from evaluate_v4_all_view_anchors import SceneAnchors, region_arrays
from evaluate_v4_odise_point_and_surface import local_surface_graph
from evaluate_v4_point_or_b import (
    choose_consensus, local_uncovered, mapped_odise, per_camera_observations, prepare_point_context,
)
from evaluate_v4_threshold_sweep import load_scene
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from sonata_full_data import ThermalGuard, persist_field, save_json, save_npz, split_lists
from sweep_v4_point_confidence_weights import projection_carriers
from v4_outside_A_decay import apply_A_decay

REGION_POOL = 'soft_m0.03_up2_down1'


def core_donors(context, choice):
    """Select completion donors using discrete region and view evidence."""
    rows = choice['chosen']
    region_kind = context['kind'][rows]
    cross_view = choice['cameras'] >= 2
    extra = np.minimum(np.minimum(choice['compatible_A'] - 1, choice['extra_cameras']), 2)
    supported = (
        (cross_view & (region_kind >= 2))
        | ((extra >= 1) & ((region_kind >= 2) | (cross_view & (region_kind >= 1))))
        | ((extra >= 2) & (cross_view | (region_kind >= 1)))
    )
    return supported & ~choice['unresolved']


def pool_context(context, joint, core, normals, edges, chunk):
    xyz, verts, indices = (context[key] for key in ('xyz', 'verts', 'ids'))
    visible, in_region = context['visible'], context['all_a']
    raw, hits, direct = point_sources(context, joint)
    del context['mapped']
    field = direct.clone()
    owner = np.full(len(xyz), -1, np.int32)
    donors = np.zeros(len(xyz), bool)
    prototypes = field[:0]
    if len(verts):
        # Retain the historical local fallback for visible outside points with no ODISE observation.
        observed = choose_consensus(indices, verts, context['native'], context['camera_seen'],
                                    context['kind'], context['agreement'], None)
        owner[verts] = context['aa'][observed['chosen']]
        donors[verts] = core_donors(context, observed)
        obs = per_camera_observations(verts, indices, observed['keep'], context['observation'],
                                      context['camera'], len(xyz))
        regional = torch.zeros_like(field)
        regional[verts] = mapped_odise(joint, context['source'], obs, len(verts))
        local_uncovered(context['graph'], xyz, context['pixel'], regional, field, owner, donors,
                        visible & ~in_region & (hits == 0), context['camera_count'])
        del regional

        pools, *_ = prototype_inputs(context, None, (raw, hits, direct), None, chunk, joint,
                                     {REGION_POOL}, core)
        prototypes = pools[REGION_POOL]
        resolved = choose_consensus(
            indices, verts, normalize(prototypes, dim=1), context['camera_seen'], context['kind'],
            context['agreement'], None, feature_rows=context['aa'], batch=chunk,
        )
        multiplicity = np.bincount(indices, minlength=len(xyz))
        single_rows = np.flatnonzero(multiplicity[indices] == 1)
        for start in range(0, len(single_rows), chunk):
            rows = single_rows[start:start+chunk]
            field[indices[rows]] = prototypes[context['aa'][rows]]
        overlap, features = overlap_vectors(context, prototypes, resolved, direct,
                                            multiplicity > 1, False, chunk)
        # Unresolved overlaps receive the same point-local vector used for
        # uncovered visible points. ODISE contributes where it was observed.
        field[overlap] = features
        rejected = observed['unresolved'] | observed['conflict']
        owner[verts[rejected]] = -1
        donors[verts[rejected]] = False
    del raw, direct
    donors &= visible
    missing = np.flatnonzero(~visible)
    if len(missing):
        carrier = projection_carriers(xyz, context['graph'], visible)
        field[missing] = field[carrier[missing]]
        source = np.flatnonzero(donors)
        if len(source):
            filled, vectors = surface_completion(xyz, normals, owner, missing, source, field[source])
            field[filled] = vectors
    if len(prototypes):
        normal_unit = normalize(torch.as_tensor(normals), dim=1).numpy()
        surface = local_surface_graph(xyz, normal_unit, edges, owner)
        apply_A_decay(field, prototypes, xyz, surface, visible, in_region, owner, donors)
    return field


def generate_scene(scene, cache, joint, geometry, destination, bank_file, chunk):
    evidence, meta, xyz, frames, _, seen = load_scene(cache/'evidence', scene, dict(anchor_seed=374, anchors=1))
    if meta['split'] != 'train':
        raise ValueError(f'{scene}: expected training evidence')
    anchors = SceneAnchors(evidence, xyz, frames, indexed=True, indexed_proposals=True,
                           bank_device='cpu', prefetch_io=True, bank_file=bank_file)
    regions, _ = anchors.schedule(first_only=False)
    core = (np.concatenate([np.isin(region.points, region.core) for region in regions])
            if regions else np.empty(0, bool))
    prepared = (meta, frames, region_arrays(regions, anchors, False, seen), anchors.point_masks)
    context = prepare_point_context(scene, cache, evidence, joint, prepared=prepared,
                                    geometry=(xyz, anchors.graph), pixel_stats=anchors.banks[2:])
    del prepared, regions, anchors
    if not context['visible'].any():
        raise ValueError(f'{scene}: no direct visual observations')
    with np.load(geometry, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('coord', 'color', 'normal')}
        np.testing.assert_array_equal(arrays['coord'], xyz)
        if 'edges' in archive:
            edges = archive['edges']
        else:
            graph = context['graph'].tocoo()
            edges = np.column_stack((graph.row, graph.col))
            edges = edges[edges[:, 0] < edges[:, 1]]
    field = pool_context(context, joint, core, arrays['normal'], edges, chunk)
    if field.shape != (len(xyz), 768) or field.dtype != torch.float32:
        raise ValueError(f'{scene}: unexpected semantic field shape or dtype')
    for rows in field.split(32768):
        if not bool(torch.isfinite(rows).all() & (rows.norm(dim=1) > 0).all()):
            raise ValueError(f'{scene}: invalid semantic feature')
    destination.mkdir(parents=True, exist_ok=True)
    persist_field(destination/'new-f3d.npy', field)
    save_npz(destination/'new-meta.npz', True, **arrays, unobserved=~context['visible'])
    save_json(destination/'ready.json', dict(scene=scene, vertices=len(xyz), frames=len(frames)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Directory containing one target folder per scene')
    parser.add_argument('--evidence', type=Path, help='Optional existing capture root containing evidence/ and maskclip/')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--frame-batch', type=int, default=4)
    parser.add_argument('--scratch', type=Path, help='Filesystem for temporary projected observations')
    parser.add_argument('--odise-weights', type=Path, default=Path('weights'))
    args = parser.parse_args()
    train = split_lists()['train']
    scenes = args.scenes or train
    if len(set(scenes)) != len(scenes) or set(scenes) - set(train) or args.frame_batch < 1:
        parser.error('Expected unique official training scenes and a positive frame batch')
    torch.set_num_threads(2)
    adapter = args.inputs/'inputs/joint-projection.npz'
    joint = JointCalibration.from_file(adapter)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    plan = dict(recipe='pooled-point-semantics', inputs=str(args.inputs.resolve()),
                calibration_sha256=sha256(adapter.read_bytes()).hexdigest(),
                evidence=str(args.evidence.resolve()) if args.evidence else None)
    thermal = ThermalGuard()
    models = None
    with (args.output/'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = args.output/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Output contains targets for another input configuration')
        save_json(plan_path, plan)
        for index, scene in enumerate(scenes, 1):
            destination = args.output/scene
            if all((destination/name).exists() for name in ('ready.json', 'new-f3d.npy', 'new-meta.npz')):
                continue
            geometry = args.inputs/'geometry/train'/f'{scene}.npz'
            with TemporaryDirectory(prefix=f'{scene}-', dir=args.scratch) as staging:
                bank_file = Path(staging)/'camera-banks.f16'
                cache = args.evidence or Path(staging)
                if args.evidence is None:
                    if models is None:
                        models = load_frozen_model(), visual_encoder(args.odise_weights.resolve())
                    (net, transform), encoder = models
                    try:
                        capture(scene, cache, net.cuda(), transform, encoder.cuda(), thermal,
                                reference_geometry=geometry, frame_batch=args.frame_batch, prefetch_io=True)
                    finally:
                        net.cpu()
                        encoder.cpu()
                        torch.cuda.empty_cache()
                for chunk in (4096, 2048, 1024, 512):
                    try:
                        generate_scene(scene, cache, joint, geometry, destination, bank_file, chunk)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if chunk == 512:
                            raise
                    torch.cuda.empty_cache()
            print(f'{index}/{len(scenes)} {scene}', flush=True)


if __name__ == '__main__':
    main()
