#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

exec bash train.sh --target-recipe v5-pooled-view-confidence-020 --reliability-consistency "$@"
