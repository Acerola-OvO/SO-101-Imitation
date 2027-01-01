#!/usr/bin/env bash
set -euo pipefail

# Activate the training environment on the CUDA server. A mode is always required.
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${SO101_PYTHON:-python}"
export PYTHONUNBUFFERED=1
exec "$python_bin" "$repo_dir/scripts/training/train_drawer_edge50_smolvla.py" "$@"
