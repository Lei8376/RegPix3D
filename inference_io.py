"""ScanNet validation inputs, metrics, and GPU temperature guard."""

import json
import shutil
import subprocess
import time

import numpy as np

NVIDIA_SMI = shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'


def validation_scenes(path):
    scenes = path.read_text().split()
    if len(scenes) != 312 or len(set(scenes)) != len(scenes):
        raise ValueError('Expected the 312 unique official ScanNet validation scene IDs')
    return sorted(scenes)


def load_validation_scene(path):
    fields = ('coord', 'color', 'normal', 'truth20', 'truth200')
    with np.load(path, allow_pickle=False) as archive:
        if 'coord200' in archive.files:
            raise ValueError(f'{path}: RGB-D matching requires a shared ScanNet20/200 vertex order')
        data = {name: archive[name] for name in fields}
    size = len(data['coord'])
    if not size or any(data[name].shape != (size, 3) or not np.isfinite(data[name]).all()
                       for name in fields[:3]):
        raise ValueError(f'{path}: invalid coordinates, colors, or normals')
    for classes in (20, 200):
        truth = data[f'truth{classes}']
        if truth.shape != (size,) or not np.issubdtype(truth.dtype, np.integer) or (truth >= classes).any():
            raise ValueError(f'{path}: invalid ScanNet{classes} labels')
    return data


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class ThermalGuard:
    def __init__(self, high=84, low=79):
        self.high, self.low = high, low
        self.next_check = 0.
        self.maximum = 0.
        self.peak_watts = 0.
        self.pause_count = 0
        self.samples = 0

    def check(self, force=False):
        if time.monotonic() < self.next_check and not force:
            return
        limit = self.high
        while True:
            command = [NVIDIA_SMI, '-i', '0', '--query-gpu=temperature.gpu,power.draw',
                       '--format=csv,noheader,nounits']
            line = subprocess.check_output(command, text=True, timeout=8).strip()
            temperature, watts = (float(s) for s in line.split(','))
            self.maximum = max(self.maximum, temperature)
            self.peak_watts = max(self.peak_watts, watts)
            self.samples += 1
            if temperature < limit:
                break
            if limit == self.high:
                self.pause_count += 1
                print(f'GPU {temperature:g} C, pausing until below {self.low} C', flush=True)
            limit = self.low
            time.sleep(15)
        self.next_check = time.monotonic() + 15.

    def summary(self):
        return dict(gpu_max_sampled_c=self.maximum, gpu_peak_sampled_w=self.peak_watts,
                    gpu_thermal_pauses=self.pause_count, gpu_telemetry_samples=self.samples)


def counts(predicted, truth, n):
    valid = truth >= 0
    y, g = truth[valid], predicted[valid]
    correct = y[y == g]
    return np.stack([np.bincount(p, minlength=n) for p in (y, g, correct)])


def metrics(values, selected):
    gt, pred, tp = values
    supported = (gt > 0) & selected
    valid = int(supported.sum())
    return dict(mIoU=float(100 * (tp[supported] / (gt + pred - tp)[supported]).mean()) if valid else None,
                mAcc=float(100 * (tp[supported] / gt[supported]).mean()) if valid else None,
                gt_classes=valid, gt_points=int(gt[selected].sum()))
