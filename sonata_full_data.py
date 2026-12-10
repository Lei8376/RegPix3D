"""RegPix3D pipeline helpers from sonata full data."""

from project_paths import ASSET_ROOT, LEGACY_OUTPUT, SCANNET_ROOT

import json
import os

import shutil

import subprocess

import time

import numpy as np

DATASET = SCANNET_ROOT

ROOT = ASSET_ROOT

OUTPUT = LEGACY_OUTPUT

SPLITS = ('train', 'val', 'test')

NVIDIA_SMI = shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'

def scenes_for(split):
    return (DATASET / 'scannet_3d' / f'scannetv2_{split}.txt').read_text().split()

def split_lists():
    result = {key: scenes_for(key) for key in SPLITS}
    rooms = [{name.split('_')[0] for name in result[key]} for key in SPLITS]
    if [len(result[key]) for key in SPLITS] != [1201, 312, 100] or any(
            a & b for i, a in enumerate(rooms) for b in rooms[i+1:]):
        raise ValueError('Official train, val and test splits overlap or have unexpected size')
    if any(len(set(rows)) != len(rows) for rows in result.values()):
        raise ValueError('Duplicate official scenes')
    return result

def planned_epochs(run, settings):
    path = run.parent / 'epoch-target.txt'
    return int(path.read_text()) if path.is_file() else settings['epochs']

def save_npz(path, compressed=False, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part')
    with temporary.open('wb') as f:
        writer = np.savez_compressed if compressed else np.savez
        writer(f, **arrays)
    temporary.replace(path)


def persist_field(path, field):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.lib.format.write_array_header_1_0(stream,{'descr':np.dtype(np.float32).str,
                                                    'fortran_order':False,'shape':tuple(field.shape)})
        data_start=stream.tell()
        for start in range(0,len(field),32768):
            part = slice(start,start+32768)
            stream.write(memoryview(field[part].contiguous().cpu().numpy()))
        stream.flush()
        os.fsync(stream.fileno())
    if temp.stat().st_size != data_start+field.numel()*field.element_size():
        raise OSError(f'Truncated feature file {temp}')
    temp.replace(path)
    stored=np.load(path,mmap_mode='r',allow_pickle=False)
    spots=np.unique([0,len(field)//2,len(field)-1])
    np.testing.assert_array_equal(stored[spots],field[spots].cpu().numpy())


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
