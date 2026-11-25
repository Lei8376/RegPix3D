#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

env_python=${REGPIX3D_TEACHER_PYTHON:-.venv-teacher/bin/python}
odise=${REGPIX3D_ODISE_REPO:-"$PWD/third_party/ODISE"}
detectron=${REGPIX3D_DETECTRON2_REPO:-"$PWD/third_party/detectron2"}
panoptic=${REGPIX3D_PANOPTICAPI_REPO:-"$PWD/third_party/panopticapi"}
export PYTHONPATH="$detectron:$panoptic:$odise:$odise/third_party/Mask2Former${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
exec "$env_python" -u "$@"
