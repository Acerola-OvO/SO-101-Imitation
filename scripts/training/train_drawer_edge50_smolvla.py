#!/usr/bin/env python3
"""Pinned SmolVLA fine-tuning; explicit modes, no robot imports or motion."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drawer_edge_pipeline.artifacts import file_hash as sha256

from scripts.training.train_drawer_edge50_dp import (
    build_plan as build_data_plan, check_outputs, prepare_training_view, run_logged,
)

RUN = "smolvla_v1_0"
BASE_REPO = "lerobot/smolvla_base"
# Resolved from the official Hub on 2026-10-05; never silently follow moving main.
BASE_REVISION = "d9f33c94a60fb382c90dea2164c96845bd955e28"
TASK = "Approach the drawer edge, grasp it, release it, and return to the initial pose."
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
CAMERAS = {"observation.images.top": "observation.images.camera1",
           "observation.images.wrist": "observation.images.camera2"}
PACKAGES = ("lerobot", "torch", "transformers", "accelerate", "num2words", "av",
            "huggingface-hub", "safetensors", "draccus", "pyarrow")



def build_plan(repo_dir: Path) -> dict:
    """Reuse the checked ACT/DP data contract, without touching existing outputs."""
    import pyarrow.parquet as pq
    plan = build_data_plan(repo_dir)
    root, clean = Path(plan["repo_dir"]), Path(plan["clean_root"])
    info = json.loads((clean / "meta/info.json").read_text())
    for key in ["action", "observation.state"]:
        if info["features"][key].get("names") != JOINTS:
            raise ValueError(f"Unexpected joint order: {key}")
    tasks = pq.read_table(clean / "meta/tasks.parquet").to_pylist()
    if len(tasks) != 1 or tasks[0].get("task") != TASK:
        raise ValueError("Dataset task text does not match the drawer-edge task")
    features = {"observation.state": {"type": "STATE", "shape": [6]}}
    for target in CAMERAS.values():
        features[target] = {"type": "VISUAL", "shape": [3, 480, 640]}
    base_dir = root / "outputs/pretrained" / f"smolvla_base_{BASE_REVISION}"
    policy_dir = root / "outputs/pretrained" / f"smolvla_base_{BASE_REVISION}_two_camera"
    training = root / "outputs/training_datasets" / f"{RUN}_train40_stats"
    logs = root / "outputs/train_logs"
    plan.update({
        "run": RUN, "training_root": str(training), "run_dir": str(root / "outputs/train" / RUN),
        "log_path": str(logs / f"{RUN}.log"), "contract_path": str(logs / f"{RUN}.contract.json"),
        "smoke_report": str(logs / f"{RUN}.preflight.json"),
        "base_repo": BASE_REPO, "base_revision": BASE_REVISION, "base_dir": str(base_dir),
        "policy_dir": str(policy_dir), "input_features": features,
        "task": TASK, "rename_map": CAMERAS.copy(), "minimum_free_disk_gib": 30,
        "checkpoint_steps": [5000, 10000, 15000, 20000], "initialization": "official_pretrained_finetune",
        "validation_metric": "flow-matching loss; not task success or DP denoising loss",
        "scheduler": {"configured_warmup": 1000, "configured_decay": 30000,
                      "effective_warmup": 666, "effective_decay": 20000},
    })
    plan["command"] = [
        sys.executable, str(root / "scripts/training/lerobot_train_latest_state.py"),
        "--dataset.repo_id=Acerola0v0/la-chouti-cleaned", f"--dataset.root={training}",
        "--dataset.episodes=" + json.dumps([*plan["split"]["train"], *plan["split"]["val"]], separators=(",", ":")),
        "--dataset.eval_split=0.111111", "--dataset.video_backend=pyav",
        "--dataset.image_transforms.enable=false", f"--policy.path={policy_dir}",
        "--policy.device=cuda", "--policy.chunk_size=50", "--policy.n_action_steps=50",
        "--policy.n_obs_steps=1", "--policy.num_steps=10", "--policy.empty_cameras=0",
        "--policy.input_features=" + json.dumps(features, separators=(",", ":")),
        # Full policy weights are loaded afterward, strictly checked in the smoke test.
        # Avoid downloading a second copy of standalone VLM weights for initialization.
        "--policy.load_vlm_weights=false", "--policy.train_expert_only=true",
        "--policy.freeze_vision_encoder=true", "--policy.train_state_proj=true",
        "--policy.optimizer_lr=0.0001", "--policy.scheduler_warmup_steps=1000",
        "--policy.scheduler_decay_steps=30000", "--policy.push_to_hub=false",
        "--rename_map=" + json.dumps(CAMERAS, separators=(",", ":")),
        f"--output_dir={plan['run_dir']}", f"--job_name={RUN}",
        "--batch_size=8", "--steps=20000", "--log_freq=200", "--num_workers=0",
        "--eval_steps=2500", "--max_eval_samples=0", "--save_freq=5000",
        "--env_eval_freq=0", f"--seed={plan['split']['seed']}",
        "--save_checkpoint=true", "--wandb.enable=false",
    ]
    sources = [clean / "meta" / name for name in ["info.json", "split.json", "tasks.parquet", "stats.json"]]
    sources.extend(sorted((clean / "meta/episodes").glob("*/*.parquet")))
    # Metadata alone cannot detect corrected/replaced recordings.
    for folder in ["data", "videos"]:
        sources.extend(sorted(path for path in (clean / folder).rglob("*") if path.is_file()))
    for relative in ["scripts/training/train_drawer_edge50_smolvla.py",
                     "scripts/training/train_drawer_edge50_dp.py", "scripts/training/lerobot_train_latest_state.py",
                     "scripts/datasets/prepare_split_stats.py", "src/drawer_edge_pipeline/splits.py",
                     "src/drawer_edge_pipeline/artifacts.py"]:
        candidate = root / relative
        if candidate.is_file():
            sources.append(candidate)
    plan["source_sha256"] = {str(path.relative_to(root)): sha256(path) for path in sources}
    return plan


def contract_digest(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_disk(root: Path) -> float:
    free = shutil.disk_usage(root).free / 1024**3
    if free < 30:
        raise ValueError(f"Need 30 GiB for model download/checkpoints; available {free:.2f} GiB")
    return free


def check_runtime(root: Path) -> dict:
    import torch
    import transformers
    import num2words
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    if sys.version_info[:2] != (3, 12) or version("lerobot") != "0.6.1":
        raise ValueError("Use Python 3.12 and LeRobot 0.6.1 in the training environment")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required; run on the training server")
    for relative in ["scripts/training/lerobot_train_latest_state.py", "scripts/datasets/prepare_split_stats.py"]:
        if not (root / relative).is_file():
            raise ValueError(f"Missing helper: {relative}")
    return {"python": sys.executable, "gpu": torch.cuda.get_device_name(0),
            "packages": {name: version(name) for name in PACKAGES}}


def download_base(plan: dict) -> str:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=BASE_REPO, revision=BASE_REVISION, local_dir=plan["base_dir"],
                      allow_patterns=["*.json", "*.safetensors"])
    base = Path(plan["base_dir"])
    for name in ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]:
        if not (base / name).is_file():
            raise ValueError(f"Missing pretrained artifact: {name}")
    return sha256(base / "model.safetensors")


def parse_training_config(command: list[str]):
    """Exercise the same parser and pretrained overrides used by lerobot-train."""
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # register policy type
    def parse(cfg: TrainPipelineConfig):
        cfg.validate()
        return cfg
    # LeRobot 0.6.1 reads the annotation directly, without resolving postponed
    # annotations. Supply the actual dataclass before decorating this callback.
    parse.__annotations__["cfg"] = TrainPipelineConfig
    wrapped = parser.wrap()(parse)
    previous = sys.argv
    try:
        sys.argv = command[1:]
        return wrapped()
    finally:
        sys.argv = previous


def processor_overrides(config, stats, mapping):
    return {
        "preprocessor_overrides": {
            "device_processor": {"device": "cuda"},
            "normalizer_processor": {"features": {**config.input_features, **config.output_features},
                                     "norm_map": config.normalization_mapping, "stats": stats},
            "rename_observations_processor": {"rename_map": mapping},
        },
        "postprocessor_overrides": {
            "unnormalizer_processor": {"features": config.output_features,
                                       "norm_map": config.normalization_mapping, "stats": stats},
        },
    }


def base_artifact_hashes(base: Path) -> dict:
    required = ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]
    if any(not (base / name).is_file() for name in required):
        raise ValueError("Pretrained artifacts missing or changed since smoke test")
    return {str(path.relative_to(base)): sha256(path) for path in sorted(base.rglob("*"))
            if path.is_file() and ".cache" not in path.relative_to(base).parts
            and path.suffix in {".json", ".safetensors"}}


def prepare_policy_view(plan: dict) -> None:
    """Adapt only input slots; preserve official artifacts and share all weights.

    Draccus deep-merges dictionaries, so a CLI two-camera override does not
    remove camera3 from the official config. Both smoke and training use this
    explicit two-camera config with the exact original weights/processors.
    """
    base, view = Path(plan["base_dir"]), Path(plan["policy_dir"])
    artifacts = base_artifact_hashes(base)
    config = json.loads((base / "config.json").read_text())
    config["input_features"] = plan["input_features"]
    view.mkdir(parents=True, exist_ok=True)
    path = view / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError("Existing two-camera config changed; preserved without overwrite")
    else:
        with path.open("x") as handle:
            json.dump(config, handle, indent=2)
    for name in artifacts:
        if name == "config.json":
            continue
        target = view / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve() != (base / name).resolve():
                raise ValueError(f"Existing pretrained link changed; preserved: {target}")
        else:
            target.symlink_to(base / name)


def check_smoke_gate(plan: dict, packages: dict) -> None:
    path = Path(plan["smoke_report"])
    if not path.is_file():
        raise ValueError("Run --smoke-test successfully before --train")
    report = json.loads(path.read_text())
    if not report.get("success") or report.get("contract_sha256") != contract_digest(plan) or report.get("packages") != packages:
        raise ValueError("Contract/environment changed since smoke test; do not start training")
    artifacts = report.get("base_artifacts_sha256")
    if not artifacts or base_artifact_hashes(Path(plan["base_dir"])) != artifacts:
        raise ValueError("Pretrained artifacts changed since smoke test")
    if report.get("policy_artifacts_sha256") != base_artifact_hashes(Path(plan["policy_dir"])):
        raise ValueError("Two-camera policy artifacts changed since smoke test")


def real_batch_smoke(plan: dict, attempt: Path, runtime: dict) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.optim.factory import make_optimizer_and_scheduler
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS

    base_hash = download_base(plan)
    prepare_policy_view(plan)
    cfg = parse_training_config(plan["command"])
    smoke_view = {**plan, "training_root": str(attempt / "train40_stats")}
    prepare_training_view(smoke_view)
    cfg.dataset.root = Path(smoke_view["training_root"])
    train, validation = make_train_eval_datasets(cfg)
    if train.episodes != plan["split"]["train"] or validation.episodes != plan["split"]["val"]:
        raise ValueError("Actual data loader does not match the fixed 40/5 split")
    if int(train.meta.stats["action"]["count"].item()) != plan["training_frames"]:
        raise ValueError("Wrong normalization statistics")
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    print("Strictly loading full pretrained SmolVLA policy...", flush=True)
    policy = SmolVLAPolicy.from_pretrained(plan["policy_dir"], config=cfg.policy, strict=True)
    pre, post = make_pre_post_processors(cfg.policy, pretrained_path=plan["policy_dir"],
                                        dataset_stats=train.meta.stats,
                                        **processor_overrides(cfg.policy, train.meta.stats, plan["rename_map"]))
    frozen = policy.model.vlm_with_expert.vlm
    if any(p.requires_grad for p in frozen.parameters()):
        raise ValueError("Vision-language backbone must remain frozen")
    if not all(p.requires_grad for p in policy.model.state_proj.parameters()):
        raise ValueError("State projector must be trainable")

    def first_batch(dataset):
        batch = next(iter(DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)))
        if not set(batch["episode_index"].tolist()).issubset(set(dataset.episodes)):
            raise ValueError("Unexpected episode in batch")
        if any(text != TASK for text in batch["task"]):
            raise ValueError("Wrong batch task text")
        for source in CAMERAS:
            if source not in batch:
                raise ValueError(f"Missing real camera {source}")
            if batch[source].dtype == torch.uint8:
                batch[source] = batch[source].float() / 255.
        processed = pre(batch)
        if set(policy.config.image_features) != set(CAMERAS.values()):
            raise ValueError("Unexpected camera slots")
        if not all(key in processed for key in CAMERAS.values()) or OBS_LANGUAGE_TOKENS not in processed:
            raise ValueError("Processor dropped images or language")
        for source, target in CAMERAS.items():
            if not torch.equal(processed[target].cpu(), batch[source].cpu()):
                raise ValueError(f"Incorrect camera mapping: {source} -> {target}")
        images, masks = policy.prepare_images(processed)
        if len(images) != 2 or not all(mask.all().item() for mask in masks):
            raise ValueError("Both real cameras must be unmasked")
        return processed, sorted(set(batch["episode_index"].tolist()))

    print("Reading real training/validation batches...", flush=True)
    batch, train_ids = first_batch(train)
    valid_batch, val_ids = first_batch(validation)
    policy.train()
    optimizer, scheduler = make_optimizer_and_scheduler(cfg, policy)
    probe = policy.model.action_out_proj.weight
    before = probe.detach().clone()
    started = time.perf_counter()
    loss, _ = policy.forward(batch)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    params = [p for p in policy.parameters() if p.requires_grad]
    if not any(p.grad is not None and torch.any(p.grad != 0).item() for p in params):
        raise ValueError("No trainable gradients")
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
        raise ValueError("Nonfinite gradients")
    if any(p.grad is not None for p in frozen.parameters()):
        raise ValueError("Frozen backbone received gradients")
    grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.optimizer.grad_clip_norm)
    optimizer.step()
    if scheduler:
        scheduler.step()
    if torch.equal(before, probe.detach()):
        raise ValueError("Optimizer did not update action projection")
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    update_seconds = time.perf_counter() - started
    policy.eval()
    with torch.inference_mode():
        val_loss, _ = policy.forward(valid_batch)
        policy.reset()
        observations = {key: value for key, value in batch.items() if key.startswith("observation.")}
        torch.cuda.synchronize()
        started = time.perf_counter()
        predicted = post(policy.predict_action_chunk(observations)).detach().cpu()
        torch.cuda.synchronize()
        sample_seconds = time.perf_counter() - started
    if predicted.shape != (8, 50, 6) or not torch.isfinite(predicted).all() or not torch.isfinite(val_loss):
        raise ValueError("Invalid generated actions or validation loss")
    return {
        "success": True, "contract_sha256": contract_digest(plan), "packages": runtime["packages"],
        "python": runtime["python"], "gpu": runtime["gpu"], "base_revision": BASE_REVISION,
        "base_weights_sha256": base_hash, "strict_pretrained_load": True,
        "base_artifacts_sha256": base_artifact_hashes(Path(plan["base_dir"])),
        "policy_artifacts_sha256": base_artifact_hashes(Path(plan["policy_dir"])),
        "camera_mapping": plan["rename_map"], "unmasked_real_cameras": 2, "task": TASK,
        "actual_train_ids": train.episodes, "actual_val_ids": validation.episodes,
        "train_batch_episodes": train_ids, "val_batch_episodes": val_ids,
        "training_stats_frames": plan["training_frames"], "optimizer_updates": 1,
        "training_loss": float(loss), "validation_batch_loss": float(val_loss),
        "grad_norm": float(grad_norm), "update_seconds": update_seconds,
        "batch8_sample_seconds": sample_seconds, "generated_shape": list(predicted.shape),
        "predicted_min_per_joint": predicted.amin((0, 1)).tolist(),
        "predicted_max_per_joint": predicted.amax((0, 1)).tolist(),
        "trainable_parameters": sum(p.numel() for p in params),
        "total_parameters": sum(p.numel() for p in policy.parameters()),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "attempt_dir": str(attempt), "weights_saved": False, "robot_connected": False,
        "formal_training_started": False, "final_test_used": False,
        "limitations": "One update and one batch per split; not convergence, full validation, task success or Mac latency",
    }


def smoke_test(plan: dict, runtime: dict) -> None:
    gate = Path(plan["smoke_report"])
    if gate.exists():
        raise ValueError(f"Existing smoke report preserved: {gate}")
    attempt = Path(plan["repo_dir"]) / "outputs/preflight" / f"{RUN}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    attempt.mkdir(parents=True, exist_ok=False)
    with (attempt / "contract.json").open("x") as handle:
        json.dump(plan, handle, indent=2)
    with (attempt / "smoke.log").open("x", buffering=1) as log:
        class Tee:
            def write(self, value):
                sys.__stdout__.write(value)
                return log.write(value)
            def flush(self):
                sys.__stdout__.flush()
                log.flush()
        try:
            with redirect_stdout(Tee()):
                report = real_batch_smoke(plan, attempt, runtime)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=log)
            with (attempt / "failure.json").open("x") as handle:
                json.dump({"success": False, "error": str(exc), "formal_training_started": False}, handle, indent=2)
            raise
    with (attempt / "report.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    gate.parent.mkdir(parents=True, exist_ok=True)
    with gate.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    print("Smoke passed. No diagnostic weights saved; formal training has NOT started.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=ROOT)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="Check data/print command; no writes/downloads")
    modes.add_argument("--preflight", action="store_true", help="Also check CUDA/packages/disk; no model creation")
    modes.add_argument("--smoke-test", action="store_true", help="Download pinned model; one real update/sample; no weights saved")
    modes.add_argument("--train", action="store_true", help="Explicit 20K training; requires matching successful smoke report")
    args = parser.parse_args()
    try:
        plan = build_plan(args.repo_dir)
        check_outputs(plan)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        runtime = check_runtime(Path(plan["repo_dir"]))
        free = check_disk(Path(plan["repo_dir"]))
        print(json.dumps({"plan": plan, "runtime": runtime, "free_disk_gib": free}, indent=2), flush=True)
        if args.preflight:
            print("Static preflight passed. No model loaded, files written or training started.")
        elif args.smoke_test:
            smoke_test(plan, runtime)
        else:
            check_smoke_gate(plan, runtime["packages"])
            prepare_training_view(plan)
            contract = Path(plan["contract_path"])
            contract.parent.mkdir(parents=True, exist_ok=True)
            with contract.open("x") as handle:
                json.dump({**plan, "runtime": runtime}, handle, indent=2)
            code = run_logged(plan["command"], Path(plan["log_path"]), Path(plan["repo_dir"]))
            if code:
                return code if code > 0 else 128 - code
            print("Formal training finished. Offline validation and real-robot evaluation remain required.")
        return 0
    except Exception as exc:
        print(f"SmolVLA stopped: {type(exc).__name__}: {exc}; outputs preserved.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
