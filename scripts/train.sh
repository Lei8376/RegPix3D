#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

env_python=${REGPIX3D_STUDENT_PYTHON:-.venv-student/bin/python}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
exec "$env_python" -u train_semantic_student.py "$@"
