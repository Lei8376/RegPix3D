"""Filesystem configuration for RegPix3D."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent


def path(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()


DATA_ROOT = path('REGPIX3D_DATA_ROOT', PROJECT / 'data')
DATASETS = DATA_ROOT / 'datasets'
SCANNET_ROOT = DATASETS / 'scannet'
V3_ROOT = path('REGPIX3D_INPUT_ROOT', DATASETS / 'regpix3d-inputs')
V4_ROOT = DATASETS / 'regpix3d'
ASSET_ROOT = path('REGPIX3D_ASSET_ROOT', DATA_ROOT / 'cache/sonata-v1-full')
LEGACY_OUTPUT = DATA_ROOT / 'checkpoints/sonata-v1-full'
CHECKPOINT_ROOT = path('REGPIX3D_CHECKPOINT_ROOT', DATA_ROOT / 'checkpoints')
RAW_SCANS = path('REGPIX3D_RAW_SCANS', SCANNET_ROOT / 'raw/scans')
LABEL_TABLE = path('REGPIX3D_LABEL_TABLE', SCANNET_ROOT / 'scannetv2-labels.combined.tsv')
LSEG_REPO = path('REGPIX3D_LSEG_REPO', PROJECT / 'third_party/lang-seg')
SONATA_HOME = path('REGPIX3D_SONATA_HOME', PROJECT / 'weights/sonata')

V4_POOLED_ROOT = path('REGPIX3D_V4_POOL_ROOT', V4_ROOT / 'pooled-full')
V5_ROOT = path('REGPIX3D_V5_ROOT', V4_ROOT / 'v5')
V5_STORAGE = path('REGPIX3D_V5_STORAGE', V5_ROOT / 'storage')
V5_SCRATCH = path('REGPIX3D_V5_SCRATCH', V5_ROOT / 'staging')
ODISE_CACHE = path('REGPIX3D_ODISE_CACHE', DATASETS / 'odise_features')
