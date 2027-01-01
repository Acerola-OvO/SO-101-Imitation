#!/usr/bin/env bash
set -euo pipefail

# Fixed, reproducible ACT pipeline for the 50-episode drawer-edge dataset.
# Usage:
#   bash train_drawer_edge50_act.sh --preflight
#   bash train_drawer_edge50_act.sh
#   bash train_drawer_edge50_act.sh --reuse-clean-dataset

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"

source_name="so101_drawer_edge_grasp_50ep_v1_20260930_155133"
clean_name="so101_drawer_edge_grasp_50ep_clean_v2_20260930"
training_name="${clean_name}_train40stats_seed20260930"
run_name="drawer_edge50_act_clean_chunk100_action100_15k_20260930"

source_root="$repo_dir/outputs/datasets/$source_name"
clean_root="$repo_dir/outputs/datasets/$clean_name"
training_root="$repo_dir/outputs/training_datasets/$training_name"
run_dir="$repo_dir/outputs/train/$run_name"
raw_log="$repo_dir/outputs/train_logs/$run_name.log"
best_model="$repo_dir/outputs/models/drawer_edge50_act_clean_15k_best"
source_split="$repo_dir/configs/splits/drawer_edge50_split_20260930.json"
clean_split="$clean_root/meta/split.json"

steps=15000
batch_size=8
chunk_size=100
n_action_steps=100
log_freq=200
eval_steps=3000
save_freq=3000
seed=20260930
experiment=15k
checkpoint_state=inference_only
minimum_free_disk_gib=0
best_model_name=drawer_edge50_act_clean_15k_best

python_bin="${SO101_PYTHON:-python}"
train_tool="$repo_dir/scripts/training/lerobot_train_inference_checkpoints.py"
preflight_only=false
reuse_clean_dataset=false

usage() {
  cat <<'EOF'
Usage: bash train_drawer_edge50_act.sh [--experiment=50k] [--preflight] [--reuse-clean-dataset]

  --preflight             Validate and print the complete run contract, then exit.
  --experiment=50k        Train from scratch for 50K steps; reuse cleaned data and train-only stats.
  --reuse-clean-dataset   Reuse the already-built cleaned dataset after validation.
  --help                  Show this message.
EOF
}

while (($#)); do
  case "$1" in
    --preflight)
      preflight_only=true
      ;;
    --reuse-clean-dataset)
      reuse_clean_dataset=true
      ;;
    --experiment=50k)
      experiment=50k
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$experiment" == 50k ]]; then
  steps=50000
  eval_steps=2500
  save_freq=5000
  run_name=drawer_edge50_act_clean_chunk100_action100_fresh_50k_20261002
  run_dir="$repo_dir/outputs/train/$run_name"
  raw_log="$repo_dir/outputs/train_logs/$run_name.log"
  best_model_name=drawer_edge50_act_clean_50k_best
  best_model="$repo_dir/outputs/models/$best_model_name"
  train_tool="$repo_dir/scripts/training/lerobot_train_latest_state.py"
  reuse_clean_dataset=true
  checkpoint_state=latest_full
  minimum_free_disk_gib=4
fi
checkpoint_steps=""
for ((checkpoint_step=save_freq; checkpoint_step<=steps; checkpoint_step+=save_freq)); do
  checkpoint_steps+="${checkpoint_steps:+,}$checkpoint_step"
done
validation_steps=""
for ((validation_step=eval_steps; validation_step<=steps; validation_step+=eval_steps)); do
  validation_steps+="${validation_steps:+,}$validation_step"
done

if [[ "${SO101_TEST_MODE:-0}" == "1" ]]; then
  cuda_device="TEST NVIDIA GeForce RTX 4090"
  episodes_json='[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,41,42,43,44,45]'
else
  command -v "$python_bin" >/dev/null 2>&1 || {
    echo "Python executable not found: $python_bin" >&2
    exit 1
  }
  [[ -f "$train_tool" ]] || {
    echo "Missing inference-only LeRobot trainer: $train_tool" >&2
    exit 1
  }

  [[ -f "$source_split" ]] || {
    echo "Missing split file: $source_split" >&2
    exit 1
  }
  [[ -f "$source_root/meta/info.json" ]] || {
    echo "Missing source dataset: $source_root" >&2
    exit 1
  }

  validation_json="$($python_bin - "$source_root" "$source_split" <<'PY'
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.drawer_edge_pipeline.splits import load_split

dataset_root = Path(sys.argv[1])
split_path = Path(sys.argv[2])
info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
if int(info.get("total_episodes", -1)) != 50:
    raise SystemExit(f"Expected 50 episodes, found {info.get('total_episodes')}")
if int(info.get("fps", -1)) != 30:
    raise SystemExit(f"Expected 30 FPS, found {info.get('fps')}")

split = load_split(split_path, expected_dataset=dataset_root.name, expected_total=50)
selected = [*split.train, *split.val]
if len(split.train) != 40 or len(split.val) != 5 or len(split.test) != 5:
    raise SystemExit("Expected fixed 40/5/5 episode split")

episode_files = sorted((dataset_root / "meta" / "episodes").glob("*/*.parquet"))
if not episode_files:
    raise SystemExit("No episode metadata files found")
episode_table = pa.concat_tables([pq.read_table(path, columns=["episode_index", "tasks"]) for path in episode_files])
tasks_by_episode = {
    int(row["episode_index"]): tuple(row["tasks"] or [])
    for row in episode_table.to_pylist()
}
selected_tasks = {tasks_by_episode.get(episode_id, ()) for episode_id in selected}
if () in selected_tasks:
    raise SystemExit("At least one selected episode has no task label")
if len(selected_tasks) != 1:
    raise SystemExit(f"The 45 train/validation episodes must share one task, got {len(selected_tasks)}")

print(json.dumps(selected, separators=(",", ":")))
PY
)"
  episodes_json="$validation_json"

  cuda_device="$($python_bin - <<'PY'
import torch

for package in ("lerobot", "PIL", "pyarrow", "matplotlib"):
    __import__(package)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; run this pipeline on the RTX 4090 server")
print(torch.cuda.get_device_name(0))
PY
)"

  if [[ -e "$clean_root" && "$reuse_clean_dataset" != true ]]; then
    echo "Clean dataset already exists: $clean_root" >&2
    echo "Use --reuse-clean-dataset after reviewing it, or choose a new versioned name." >&2
    exit 1
  fi
  if [[ "$reuse_clean_dataset" == true ]]; then
    [[ -f "$clean_root/meta/info.json" && -f "$clean_split" ]] || {
      echo "Cannot reuse incomplete clean dataset: $clean_root" >&2
      exit 1
    }
    "$python_bin" - "$clean_root" "$clean_split" <<'PY'
import json
import sys
from pathlib import Path

from src.drawer_edge_pipeline.splits import load_split

root = Path(sys.argv[1])
split_path = Path(sys.argv[2])
info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
if int(info.get("total_episodes", -1)) != 50:
    raise SystemExit("Reusable clean dataset does not contain 50 episodes")
load_split(split_path, expected_dataset=root.name, expected_total=50)
PY
  fi

  if [[ "$experiment" == 50k ]]; then
    "$python_bin" - "$training_root" "$clean_split" "$repo_dir/outputs/train" "$clean_root" <<'PY'
import json
import shutil
import sys
from pathlib import Path
from src.drawer_edge_pipeline.splits import load_split

root = Path(sys.argv[1])
clean = Path(sys.argv[4])
split = load_split(Path(sys.argv[2]), expected_dataset=clean.name)
if not (root / 'meta/stats.json').is_file():
    raise SystemExit(f'Missing existing train-only normalization stats: {root}')
if not (root / 'data').is_dir() or not (root / 'videos').is_dir():
    raise SystemExit(f'Missing existing training data view: {root}')
for subdir in ('data', 'videos'):
    if (root / subdir).resolve() != (clean / subdir).resolve():
        raise SystemExit(f'Training view points at a different {subdir} directory')
import pyarrow.parquet as pq
expected_count = sum(int(row['length']) for path in (clean / 'meta/episodes').glob('*/*.parquet')
                     for row in pq.read_table(path, columns=['episode_index','length']).to_pylist()
                     if int(row['episode_index']) in split.train)
stats = json.loads((root / 'meta/stats.json').read_text())
if int(stats['action']['count'][0]) != expected_count:
    raise SystemExit('Train-only normalization count does not match fixed train episodes')
print(f'Train-only stats verified: 40 episodes, {expected_count} frames')
free = shutil.disk_usage(sys.argv[3]).free / 1024**3
if free < 4:
    raise SystemExit(f'Need at least 4 GiB free disk; available={free:.2f} GiB')
print(f'Free disk verified: {free:.2f} GiB')
PY
  elif [[ -e "$training_root" ]]; then
    echo "Refusing to overwrite existing output: $training_root" >&2
    exit 1
  fi
  for path in "$run_dir" "$raw_log" "$best_model"; do
    [[ ! -e "$path" ]] || {
      echo "Refusing to overwrite existing output: $path" >&2
      exit 1
    }
  done
fi

cat <<EOF
SO-101 ACT $experiment pipeline
source_dataset=$source_name
clean_dataset=$clean_name
training_dataset=$training_name
run=$run_name
split=40 train / 5 validation / 5 final test
steps=$steps
batch_size=$batch_size
chunk_size=$chunk_size
n_action_steps=$n_action_steps
log_freq=$log_freq
eval_steps=$eval_steps
save_freq=$save_freq
seed=$seed
checkpoints=$checkpoint_steps
validation_steps=$validation_steps
initialization=fresh
checkpoint_state=$checkpoint_state
minimum_free_disk_gib=$minimum_free_disk_gib
CUDA device: $cuda_device
raw_log=$raw_log
run_dir=$run_dir
best_model=$best_model
EOF

if [[ "$preflight_only" == true ]]; then
  echo "Preflight passed; no files were written."
  exit 0
fi

if [[ "${SO101_TEST_MODE:-0}" == "1" ]]; then
  echo "SO101_TEST_MODE only supports --preflight." >&2
  exit 2
fi

if [[ "$reuse_clean_dataset" != true ]]; then
  "$python_bin" -m src.drawer_edge_pipeline.trim_dataset \
    --source-root "$source_root" \
    --output-root "$clean_root" \
    --source-repo-id "$source_name" \
    --output-repo-id "$clean_name" \
    --split-file "$source_split" \
    --output-split-file "$clean_split"
fi

if [[ "$experiment" != 50k ]]; then
mkdir -p "$training_root"
cp -R "$clean_root/meta" "$training_root/meta"
ln -s "$clean_root/data" "$training_root/data"
ln -s "$clean_root/videos" "$training_root/videos"
"$python_bin" "$repo_dir/scripts/datasets/prepare_split_stats.py" \
  --dataset-root "$clean_root" \
  --split-file "$clean_split" \
  --output-root "$training_root"
fi

mkdir -p "$(dirname "$raw_log")"
"$python_bin" -m src.drawer_edge_pipeline.environment \
  --repo-dir "$repo_dir" --output "${raw_log%.log}.environment.json"
train_command=(
  "$python_bin"
  "$train_tool"
  "--dataset.repo_id=$training_name"
  "--dataset.root=$training_root"
  "--dataset.episodes=$episodes_json"
  "--dataset.eval_split=0.111111"
  "--policy.type=act"
  "--policy.chunk_size=$chunk_size"
  "--policy.n_action_steps=$n_action_steps"
  "--policy.device=cuda"
  "--output_dir=$run_dir"
  "--job_name=$run_name"
  "--batch_size=$batch_size"
  "--steps=$steps"
  "--log_freq=$log_freq"
  "--eval_steps=$eval_steps"
  "--save_freq=$save_freq"
  "--env_eval_freq=0"
  "--seed=$seed"
  "--save_checkpoint=true"
  "--wandb.enable=false"
  "--policy.push_to_hub=false"
)

echo "Starting LeRobot training; full console output is saved to $raw_log"
set +e
"${train_command[@]}" 2>&1 | tee "$raw_log"
train_rc=${PIPESTATUS[0]}
set -e
if ((train_rc != 0)); then
  echo "Training failed with exit code $train_rc; partial log: $raw_log" >&2
  exit "$train_rc"
fi

"$python_bin" -m src.drawer_edge_pipeline.training_report \
  --run-dir "$run_dir" \
  --raw-log "$raw_log" \
  --trim-report "$clean_root/meta/trim_report.json" \
  --checkpoint-steps "$checkpoint_steps" \
  --validation-steps "$validation_steps" \
  --best-model-name "$best_model_name"
cp "${raw_log%.log}.environment.json" "$run_dir/reports/environment.json"

selected_checkpoint="$($python_bin - "$run_dir/reports/checkpoint_ranking.json" <<'PY'
import json
import sys
from pathlib import Path

ranking = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(ranking["selected_checkpoint"])
PY
)"

"$python_bin" -m src.drawer_edge_pipeline.evaluate_checkpoint \
  --checkpoint "$selected_checkpoint" \
  --dataset-root "$clean_root" \
  --split-file "$clean_split" \
  --device cuda \
  --batch-size "$batch_size"

cat <<EOF
Pipeline complete.
Best checkpoint: $selected_checkpoint
Best model copy: $best_model
Training report: $run_dir/reports/report.md
Comparison chart: $run_dir/reports/checkpoint_comparison.png
Final test metrics: $run_dir/reports/final_test_metrics.json
EOF
