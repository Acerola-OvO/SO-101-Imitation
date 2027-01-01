#!/usr/bin/env python3
"""Fresh DP baseline on the reviewed edge50 dataset; never starts robot motion."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drawer_edge_pipeline.splits import load_split

CLEAN_NAME = "so101_drawer_edge_grasp_50ep_clean_v2_20260930"
RUN_NAME = "dp_v1_0"


def build_plan(repo_dir: Path) -> dict:
    """Validate the data contract and emit the exact training command without writes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    repo_dir = repo_dir.resolve()
    clean = repo_dir / "outputs/datasets" / CLEAN_NAME
    info = json.loads((clean / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("total_episodes") != 50 or info.get("fps") != 30:
        raise ValueError("Expected the reviewed dataset with 50 episodes and 30 FPS")
    for key, shape in (("action", [6]), ("observation.state", [6]),
                       ("observation.images.wrist", [480, 640, 3]),
                       ("observation.images.top", [480, 640, 3])):
        if info.get("features", {}).get(key, {}).get("shape") != shape:
            raise ValueError(f"Unexpected feature shape: {key}")
    if not any((clean / "data").rglob("*.parquet")) or not any((clean / "videos").rglob("*.mp4")):
        raise ValueError(f"Missing local data/videos: {clean}")
    split = load_split(clean / "meta/split.json", expected_dataset=CLEAN_NAME)
    original = load_split(repo_dir / "configs/splits/drawer_edge50_split_20260930.json",
                          expected_dataset="so101_drawer_edge_grasp_50ep_v1_20260930_155133")
    if (split.train, split.val, split.test, split.seed) != (
            original.train, original.val, original.test, original.seed):
        raise ValueError("Clean dataset no longer matches the fixed ACT split")
    files = sorted((clean / "meta/episodes").glob("*/*.parquet"))
    if not files:
        raise ValueError("Missing episode metadata")
    table = pa.concat_tables([pq.read_table(path, columns=["episode_index", "length", "tasks"])
                             for path in files])
    rows = {int(row["episode_index"]): row for row in table.to_pylist()}
    if len(table) != 50 or set(rows) != set(range(50)):
        raise ValueError("Expected metadata for exactly episodes 0..49")
    selected = [*split.train, *split.val]  # LeRobot holds out the last five, per task.
    tasks = {tuple(rows[index]["tasks"] or []) for index in selected}
    if len(tasks) != 1 or () in tasks:
        raise ValueError("All train/validation episodes must have one task in common")
    if any(int(rows[index]["length"]) < 16 for index in selected):
        raise ValueError("A selected episode is shorter than the 16-step horizon")
    training_root = repo_dir / "outputs/training_datasets/dp_v1_0_train40_stats"
    run_dir = repo_dir / "outputs/train" / RUN_NAME
    log_path = repo_dir / "outputs/train_logs/dp_v1_0.log"
    contract_path = log_path.with_suffix(".contract.json")
    command = [
        sys.executable, str(repo_dir / "scripts/training/lerobot_train_latest_state.py"),
        "--dataset.repo_id=Acerola0v0/la-chouti-cleaned",
        f"--dataset.root={training_root}",
        f"--dataset.episodes={json.dumps(selected, separators=(',', ':'))}",
        "--dataset.eval_split=0.111111", "--dataset.video_backend=pyav",
        "--policy.type=diffusion", "--policy.device=cuda",
        "--policy.horizon=16", "--policy.n_obs_steps=2", "--policy.n_action_steps=8",
        "--policy.drop_n_last_frames=7", "--policy.use_group_norm=true",
        "--policy.pretrained_backbone_weights=null",
        "--policy.optimizer_lr=0.0001", "--policy.optimizer_weight_decay=0.000001",
        "--policy.scheduler_name=cosine", "--policy.scheduler_warmup_steps=500",
        "--policy.noise_scheduler_type=DDPM", "--policy.num_train_timesteps=100",
        "--policy.num_inference_steps=100", "--policy.push_to_hub=false",
        f"--output_dir={run_dir}", f"--job_name={RUN_NAME}",
        "--batch_size=8", "--steps=50000", "--log_freq=200",
        "--eval_steps=2500", "--max_eval_samples=0", "--save_freq=5000",
        "--env_eval_freq=0", f"--seed={split.seed}",
        "--save_checkpoint=true", "--wandb.enable=false",
    ]
    return {
        "run": RUN_NAME, "repo_dir": str(repo_dir), "clean_root": str(clean),
        "training_root": str(training_root), "run_dir": str(run_dir),
        "log_path": str(log_path), "contract_path": str(contract_path),
        "split": split.to_dict(), "training_frames": sum(int(rows[i]["length"]) for i in split.train),
        "command": command, "minimum_free_disk_gib": 20,
        "checkpoint_steps": list(range(5000, 50001, 5000)),
        "initialization": "fresh", "checkpoint_state": "latest_full",
        "validation_metric": "stochastic denoising MSE; not ACT L1 or task success",
        "paper_replication": False,
    }


def check_outputs(plan: dict) -> None:
    for key in ("run_dir", "training_root", "log_path", "contract_path"):
        path = Path(plan[key])
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to overwrite existing output: {path}")


def check_disk(repo_dir: Path) -> float:
    free_gib = shutil.disk_usage(repo_dir).free / 1024**3
    if free_gib < 20:
        raise ValueError(f"DP checkpoints need at least 20 GiB free disk for this run; available={free_gib:.2f} GiB")
    return free_gib


def check_runtime(repo_dir: Path) -> dict:
    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"Activate lerobot312 (Python 3.12), not {sys.version.split()[0]}")
    for package in ("torch", "lerobot", "diffusers", "accelerate", "av", "pyarrow", "torchvision"):
        try:
            __import__(package)
        except ImportError as exc:
            raise ValueError("Missing training dependency. Run: python -m pip install "
                             "'lerobot[training,diffusion,av-dep]==0.6.1'") from exc
    if version("lerobot") != "0.6.1":
        raise ValueError("This launcher is checked against LeRobot 0.6.1; do not silently change versions")
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable: train on the GPU server, not the Mac")
    for relative in ("scripts/training/lerobot_train_latest_state.py",
                     "scripts/datasets/prepare_split_stats.py"):
        if not (repo_dir / relative).is_file():
            raise ValueError(f"Missing project helper: {relative}; sync the project first")
    return {"python": sys.executable, "cuda_device": torch.cuda.get_device_name(0),
            "packages": {name: version(name) for name in ("lerobot", "torch", "diffusers", "av")}}


def prepare_training_view(plan: dict) -> None:
    """Copy metadata only; keep videos and source statistics unchanged."""
    clean, training = Path(plan["clean_root"]), Path(plan["training_root"])
    training.mkdir(parents=True, exist_ok=False)
    shutil.copytree(clean / "meta", training / "meta")
    for subdir in ("data", "videos"):
        (training / subdir).symlink_to(clean / subdir, target_is_directory=True)
    subprocess.run([
        sys.executable, str(Path(plan["repo_dir"]) / "scripts/datasets/prepare_split_stats.py"),
        "--dataset-root", str(clean), "--split-file", str(clean / "meta/split.json"),
        "--output-root", str(training),
    ], cwd=plan["repo_dir"], check=True)
    stats = json.loads((training / "meta/stats.json").read_text())
    if int(stats["action"]["count"][0]) != plan["training_frames"]:
        raise ValueError("Train-only normalization count does not match the 40 training episodes")


def run_logged(command: list[str], log_path: Path, cwd: Path) -> int:
    """Tee console output without hiding the trainer's exit status."""
    with log_path.open("x", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Validate dataset and print command; no CUDA check or writes")
    modes.add_argument("--preflight", action="store_true", help="Also check CUDA/dependencies/disk; no training or writes")
    args = parser.parse_args()
    try:
        plan = build_plan(args.repo_dir)
        check_outputs(plan)
        if args.dry_run:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            return 0
        plan["environment"] = check_runtime(Path(plan["repo_dir"]))
        plan["free_disk_gib"] = check_disk(Path(plan["repo_dir"]))
        print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
        if args.preflight:
            print("Preflight passed; no files written and no training started.")
            return 0
        prepare_training_view(plan)
        contract = Path(plan["contract_path"])
        contract.parent.mkdir(parents=True, exist_ok=True)
        with contract.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2, ensure_ascii=False)
        code = run_logged(plan["command"], Path(plan["log_path"]), Path(plan["repo_dir"]))
        if code:
            print(f"Training failed (exit={code}); outputs retained for inspection, do not overwrite.", file=sys.stderr)
            return code if code > 0 else 128 - code
        print(f"Training finished. Final checkpoint: {plan['run_dir']}/checkpoints/050000/pretrained_model")
        print("Compare saved checkpoints on the real task; no automatic ACT ranking or final-test evaluation was run.")
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"DP launcher stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
