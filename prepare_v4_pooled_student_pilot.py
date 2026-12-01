"""Materialize the selected pooled V4 targets for a student experiment."""

import argparse
import gc
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_odise_point_and_surface import local_surface_graph
from evaluate_v4_residual_A_pilot import load_selected_semantics
from evaluate_v4_view_semantics import V3
from prepare_v4_confidence_targets import write_array
from sonata_full_data import ThermalGuard, save_json, save_npz, split_lists
from v4_outside_A_decay import apply_A_decay


RECIPE = 'v4-pooled-compatible-gray-decay15-confidence-v1'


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
        from run_v4_selected_full_targets import persist_field
        persist_field(out/'new-f3d.npy', field)
    else:
        write_array(out/'new-f3d.npy', field.cpu().numpy())
    save_npz(out/'new-meta.npz', True, **arrays, confidence=confidence,
             unobserved=~context['visible'], edges=edges.astype(np.int32))
    levels, counts = np.unique(confidence, return_counts=True)
    recipe = RECIPE + '-full-matching-pilot' if full_projection_match else RECIPE
    record = dict(recipe=recipe, scene=scene, vertices=len(idx.xyz), frames=len(meta['frames']),
                  decay_vertices=len(changed), seconds=monotonic()-start,
                  confidence={f'{level:.2f}': int(n) for level, n in zip(levels, counts, strict=True)})
    save_json(out/'ready.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    scenes = json.loads(args.plan.read_bytes())['train']
    if not scenes or len(scenes) != len(set(scenes)) or not set(scenes) <= set(split_lists()['train']):
        parser.error('Expected unique official train scenes')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    thermal = ThermalGuard()
    for index, scene in enumerate(scenes, 1):
        out = args.out/scene
        ready = out/'ready.json'
        if ready.is_file():
            header = json.loads(ready.read_bytes())
            if header['recipe'] != RECIPE or header['scene'] != scene:
                raise ValueError(f'{ready}: conflicting target recipe or scene')
            continue
        thermal.check()
        record = export_scene(scene, args.evidence, joint, out)
        print(index, '/', len(scenes), json.dumps(record), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
