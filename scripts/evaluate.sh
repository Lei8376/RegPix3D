#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
exec "${REGPIX3D_STUDENT_PYTHON:-.venv-student/bin/python}" -u evaluate_semantics.py "$@"
