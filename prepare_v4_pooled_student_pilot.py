"""Materialize the selected pooled V4 targets for a student experiment."""

import argparse
import gc
import json
from pathlib import Path

import torch

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_view_semantics import V3
from sonata_full_data import ThermalGuard, save_json, split_lists
from v7_target_pipeline import POOLED_RECIPE as RECIPE, export_scene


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
