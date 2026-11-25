"""RegPix3D pipeline helpers from project."""

from project_paths import DATASETS

import struct

import numpy as np

ROOT = DATASETS

SCANNET = ROOT / 'scannet'

def scan_calibration(header, output_size):
    binary = header.read_bytes()
    version, name_len = struct.unpack_from('<IQ', binary)
    offset = 12 + name_len
    if version != 4:
        raise ValueError(f'Unsupported calibration header {header}')
    color_k, color_pose, depth_k, depth_pose = np.frombuffer(
        binary, dtype='<f4', offset=offset, count=64).copy().reshape(4, 4, 4)
    _, _, cw, ch, dw, dh, depth_shift, total = struct.unpack_from('<iiIIIIfQ', binary, offset + 256)
    if not np.allclose(color_pose, np.eye(4)) or not np.allclose(depth_pose, np.eye(4)):
        raise ValueError(f'This pilot expects shared calibrated optical coordinates in {header}')
    color_k[:2] *= (np.array(output_size) / [cw, ch])[:, None]
    depth_k[:2] *= (np.array(output_size) / [dw, dh])[:, None]
    metadata = dict(sensor=binary[12:offset].decode(), original_rgb_size=[cw, ch],
                    original_depth_size=[dw, dh], rgb_intrinsic=color_k.tolist(),
                    depth_intrinsic=depth_k.tolist(), depth_shift=depth_shift, raw_frames=total)
    return depth_k, color_k, depth_shift, metadata
