#!/usr/bin/env bash
set -euo pipefail

# Run on the CUDA server after activating lerobot312.
# --dry-run prints the checked contract; --preflight also checks the GPU and disk.
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${SO101_PYTHON:-python}"
export PYTHONUNBUFFERED=1
exec "$python_bin" "$repo_dir/scripts/training/train_drawer_edge50_dp.py" "$@"
