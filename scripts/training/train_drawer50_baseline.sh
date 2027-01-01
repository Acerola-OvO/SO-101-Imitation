#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( "$1" != "act" && "$1" != "diffusion" ) ]]; then
  echo "Usage: bash scripts/training/train_drawer50_baseline.sh act [chunk_size=100] | diffusion" >&2
  exit 2
fi

model_name="$1"
if [[ "$model_name" == "act" ]]; then
  act_chunk_size="${2:-100}"
  if [[ ! "$act_chunk_size" =~ ^[1-9][0-9]*$ ]] || (( act_chunk_size < 10 )); then
    echo "ACT chunk_size must be an integer >= 10 (n_action_steps=10)." >&2
    exit 2
  fi
  run_name="drawer50_act_chunk${act_chunk_size}_pilot_20260930"
else
  if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/training/train_drawer50_baseline.sh diffusion" >&2
    exit 2
  fi
  run_name="drawer50_diffusion_pilot_20260930"
fi

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
dataset_name="so101_drawer_full_50ep_pilot_20260928"
dataset_root="$repo_dir/outputs/datasets/$dataset_name"
split_file="$repo_dir/configs/splits/drawer50_split_20260928.json"
output_dir="$repo_dir/outputs/train/$run_name"

command -v lerobot-train >/dev/null || { echo "Activate the LeRobot Python 3.12 environment first." >&2; exit 1; }
python - <<'PYCHECK'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU unavailable. Run this script on the RTX 4090 server, not the Mac.")
print("CUDA device:", torch.cuda.get_device_name(0))
PYCHECK
[[ -f "$dataset_root/meta/info.json" ]] || { echo "Dataset missing: $dataset_root" >&2; exit 1; }
[[ ! -e "$output_dir" ]] || { echo "Output already exists: $output_dir (resume or choose another name)." >&2; exit 1; }

episodes="$(python - "$split_file" "$dataset_root/meta/info.json" <<'PY'
import json
import sys

split = json.load(open(sys.argv[1]))
info = json.load(open(sys.argv[2]))
train, val, test = (split[name] for name in ("train", "val", "test"))
assert info["total_episodes"] == 50 and info["fps"] == 30, info
assert (len(train), len(val), len(test)) == (40, 5, 5)
assert sorted(train + val + test) == list(range(50))
print(json.dumps(train + val, separators=(",", ":")))
PY
)"

common=(
  "--dataset.repo_id=$dataset_name"
  "--dataset.root=$dataset_root"
  "--dataset.episodes=$episodes"
  "--dataset.eval_split=0.111111"
  "--policy.device=cuda"
  "--output_dir=$output_dir"
  "--job_name=$run_name"
  "--batch_size=8"
  "--steps=10000"
  "--eval_steps=2000"
  "--save_freq=2000"
  "--env_eval_freq=0"
  "--seed=20260928"
  "--save_checkpoint=true"
  "--wandb.enable=false"
  "--policy.push_to_hub=false"
)

if [[ "$model_name" == "act" ]]; then
  policy=("--policy.type=act" "--policy.chunk_size=$act_chunk_size" "--policy.n_action_steps=10")
else
  python -c 'import diffusers' || { echo "Install the matching LeRobot diffusion extra in this environment." >&2; exit 1; }
  policy=("--policy.type=diffusion" "--policy.horizon=32" "--policy.n_action_steps=10")
fi

echo "Pilot split: 40 train, 5 validation, 5 excluded test episodes."
echo "Run: $run_name; validation and checkpoint every 2000 steps (2K/4K/6K/8K/10K)."
echo "Note: source dataset normalization stats cover all 50 episodes; recompute train-only stats before formal testing."
exec lerobot-train "${common[@]}" "${policy[@]}"
