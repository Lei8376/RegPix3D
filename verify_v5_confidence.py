"""Verify V5 uses the production V4 vectors and reproduce its semantic metrics."""
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch

from evaluate_f3d_semantic_visibility import JointCalibration
from run_v4_full_targets import score_features
from run_v5_confidence import OUT, V3, V4
from sonata_full_data import save_json
from sonata_teacher_readout import label_maps, train_ground_truth


def main():
    while True:
        export = json.loads((OUT/'status.json').read_text())
        if export['phase'] == 'completed':
            break
        sleep(30)
    plan = json.loads((OUT/'plan.json').read_text())
    scenes = plan['scenes']
    output = OUT/'verification.json'
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    maps = label_maps()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    saved = OUT/'targets'/'summary.json'
    if extract_scenes(saved) != set(scenes):
        raise ValueError('V5 target manifest differs from the approved scene list')
    reference = V4/'teacher-metrics'
    for position, scene in enumerate(scenes, 1):
        target = OUT/'targets'/scene
        old = V4/'targets'/scene
        field_path = target/'new-f3d.npy'
        if not field_path.samefile(old/'new-f3d.npy') or not (target/'new-meta.npz').samefile(old/'new-meta.npz'):
            raise ValueError(f'{scene}: V5 is not using the original V4 feature and geometry files')
        field = np.load(field_path, mmap_mode='c', allow_pickle=False)
        confidence = np.load(target/'confidence.npy', allow_pickle=False)
        with np.load(target/'new-meta.npz', allow_pickle=False) as meta:
            base = meta['confidence']
            hidden = meta['unobserved']
        if (confidence.shape != base.shape or confidence.dtype != np.float32
                or not np.all((0 <= confidence) & (confidence <= 1))
                or not np.array_equal(confidence[hidden], base[hidden])):
            raise ValueError(f'{scene}: invalid V5 confidence')
        expected = json.loads((reference/'scenes'/f'{scene}.json').read_text())
        truth, provenance = train_ground_truth(scene, V3/'geometry', maps)
        actual = score_features(scene, field, hidden, confidence, truth, provenance, joint)
        if any(actual[key] != expected[key] for key in ('vertices', 'observed', 'counts')):
            raise ValueError(f'{scene}: V5 semantic counts differ from V4')
        save_json(output, dict(phase='checking', verified=position, total=len(scenes), scene=scene))
    baseline = json.loads((reference/'summary.json').read_text())
    save_json(output, dict(phase='completed', verified=len(scenes), total=len(scenes),
                           identical_semantic_counts=True, metrics=baseline['metrics']))


def extract_scenes(path):
    return set(json.loads(path.read_text()))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        report = OUT/'verification.json'
        progress = json.loads(report.read_text()) if report.exists() else {}
        save_json(report, dict(progress, phase='failed', error=str(error)))
        raise
