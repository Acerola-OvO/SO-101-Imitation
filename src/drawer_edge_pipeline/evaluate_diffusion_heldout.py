"""Evaluate the validation-selected DP checkpoint on the fixed held-out test5.

Reuses the validation sampler/metrics; new runs require matching v2 source identity. No training or robot imports.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from . import evaluate_diffusion as original
from .evaluate_diffusion import (
    evaluate_episode,
)
from .splits import load_split
from .artifacts import (
    evaluation_identity, file_hash, require_evaluation_identity, write_metrics_csv,
)
from .dataset_contract import TEST_IDS, VAL_IDS, action_names, saved_action_ranges, validation_ids
from .metrics import ActionMetrics

SEEDS = [20260930, 20260931, 20260932]
STEPS = [30000, 40000, 50000]
VAL_LENGTHS = {26: 375, 32: 319, 47: 314, 19: 312, 43: 354}
TEST_LENGTHS = {14: 300, 46: 313, 40: 320, 25: 347, 29: 332}


def choose_validation_winner(report):
    protocol = report["protocol"]
    if (not report.get("complete") or protocol.get("scope") != "validation_only"
            or protocol.get("validation_ids") != VAL_IDS
            or protocol.get("excluded_test_ids") != TEST_IDS
            or protocol.get("seeds") != SEEDS or protocol.get("steps") != STEPS
            or protocol.get("stride") != 1 or protocol.get("max_batches_per_episode") != 0
            or sorted(cp["step"] for cp in report["results"]) != STEPS):
        raise ValueError("Selection requires complete three-checkpoint, three-seed validation")
    ranked = []
    for cp in report["results"]:
        if [run["seed"] for run in cp["seeds"]] != SEEDS:
            raise ValueError("Incomplete/duplicate validation sampling seeds")
        values = []
        for run in cp["seeds"]:
            metric = run["overall"]
            value = metric["normalized_mae"]
            if (metric["frames"] != 1674 or metric["valid_action_pairs"] != 13252
                    or not np.isfinite(value) or value < 0):
                raise ValueError("Incomplete/nonfinite validation action metrics")
            episodes = run.get("episodes", [])
            if [row["episode_id"] for row in episodes] != VAL_IDS:
                raise ValueError("Incomplete validation episode coverage")
            for row in episodes:
                length = VAL_LENGTHS[row["episode_id"]]
                if row["frames"] != length or row["valid_action_pairs"] != length * 8 - 28:
                    raise ValueError("Incomplete validation episode action-window coverage")
            values.append(value)
        ranked.append((float(np.mean(values)), cp["step"], cp["model_sha256"]))
    score, step, digest = min(ranked)
    return {"step": step, "model_sha256": digest, "validation_normalized_mae": score,
            "rule": "minimum three-seed mean valid-eight-step range-normalized MAE; tie earlier step",
            "candidate_steps": list(STEPS)}


def validate_test_contract(validation, protocol, model_sha256):
    selection = choose_validation_winner(validation)
    require_evaluation_identity(validation, protocol, "dp")
    keys = ["dataset_root", "split_sha256", "training_normalizer_sha256", "policy_config",
            "action_names", "action_ranges", "packages", "batch_size", "seeds",
            "opening_threshold_action_units", "stride", "device"]
    if any(validation["protocol"].get(key) != protocol.get(key) for key in keys):
        raise ValueError("Final test must preserve the validation evaluation contract")
    if model_sha256 != selection["model_sha256"]:
        raise ValueError("Selected checkpoint weights do not match the validation report")


def dataset_fingerprint(root):
    files = [path for folder in ("meta", "data", "videos") for path in (root / folder).rglob("*")
             if path.is_file() and path.suffix in {".json", ".jsonl", ".parquet", ".mp4"}]
    if not files:
        raise ValueError("No dataset input files found")
    return {str(path.relative_to(root)): file_hash(path) for path in sorted(files)}


def verify_episode_coverage(row, length):
    path = Path(row["raw_predictions"])
    with np.load(path, allow_pickle=False) as raw:
        predicted, target = raw["predicted"], raw["target"]
        valid, opening = raw["valid"], raw["demonstration_opening"]
        expected = np.arange(length)[:, None] + np.arange(8)[None, :] < length
        if (row["frames"] != length or predicted.shape != (length, 8, 6)
                or target.shape != predicted.shape or not np.isfinite(predicted).all()
                or not np.isfinite(target).all()
                or not np.array_equal(raw["frame_index"], np.arange(length))
                or valid.dtype != np.bool_ or not np.array_equal(valid, expected)
                or opening.shape != valid.shape or opening.dtype != np.bool_
                or np.any(opening & ~valid)
                or row["valid_action_pairs"] != int(expected.sum())):
            raise ValueError("Invalid raw frame/action-window coverage")
    return {"path": str(path), "sha256": file_hash(path), "frames": length,
            "valid_action_pairs": int(expected.sum())}


def write_report(root, result):
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in ("metrics.json", "metrics.csv", "report.md")):
        raise FileExistsError(f"Refusing to overwrite test report: {root}")
    with (root / "metrics.json").open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
    columns = ["checkpoint_step", "seed", "scope", "episode_id", "frames", "valid_action_pairs",
               "denoising_loss", "normalized_mae", "gripper_mae", "opening_action_pairs",
               "opening_gripper_mae", "opening_gripper_signed_error",
               "batch_inference_seconds_mean", "batch_inference_seconds_p95"]
    write_metrics_csv(root / "metrics.csv", result["results"], columns)
    lines = ["# DP 最终离线测试", "", f"完整覆盖与原始预测核验：{result['complete']}", "",
             f"验证集冻结选择：{result['selection']['step']} updates。测试集不参与选模。", "",
             "示范观测条件下的开环动作误差，不是闭环任务成功率。", "",
             "| 指标 | 三采样种子均值 ± 总体 SD |", "|---|---:|"]
    rows = [run["overall"] for run in result["results"][0]["seeds"]]
    for key in ("denoising_loss", "normalized_mae", "gripper_mae", "opening_gripper_mae",
                "opening_gripper_signed_error", "batch_inference_seconds_mean",
                "batch_inference_seconds_p95"):
        values = [row[key] for row in rows]
        rendered = ("N/A（存在不适用值）" if any(value is None for value in values)
                    else f"{np.mean(values):.9f} ± {np.std(values):.9f}")
        lines.append(f"| {key} | {rendered} |")
    lines.extend(["", "- DDPM100，horizon=16、n_obs_steps=2、n_action_steps=8；全部观测 stride=1。",
                  "- 动作误差排除未来 padding；去噪 loss 沿用训练配置，不屏蔽 padding。",
                  "- Opening 为示范夹爪指令增量 ≥1；signed=预测−示范，负值表示开口偏小。",
                  "- MAE 单位为录制 action 单位，不是毫米；重叠窗口不是独立任务试验。",
                  "- 服务器 batch=8 采样耗时，不是 Mac 单步推理或完整控制循环延迟。",
                  "- 三种子 SD 不是置信区间或跨训练种子泛化误差。", ""])
    with (root / "report.md").open("x") as handle:
        handle.write("\n".join(lines))


def evaluate(args):
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    validation = json.loads(args.validation_report.read_text())
    selection = choose_validation_winner(validation)
    if args.device != "cuda" or not torch.cuda.is_available():
        raise ValueError("Keep the original CUDA validation device")
    split_path = args.dataset_root / "meta/split.json"
    split = load_split(split_path, expected_dataset=args.dataset_root.name)
    validation_ids(split.to_dict())
    checkpoint = args.run_dir / "checkpoints" / f"{selection['step']:06d}" / "pretrained_model"
    config = DiffusionConfig.from_pretrained(str(checkpoint))
    if (config.horizon, config.n_obs_steps, config.n_action_steps,
            config.noise_scheduler_type, config.num_inference_steps) != (16, 2, 8, "DDPM", 100):
        raise ValueError("Keep DP 16/2/8 DDPM100")
    metadata = LeRobotDatasetMetadata(args.dataset_root.name, root=args.dataset_root)
    names = action_names(metadata)
    ranges, normalizer_hash = saved_action_ranges(checkpoint)
    gripper = names.index("gripper.pos")
    model_hash = file_hash(checkpoint / "model.safetensors")
    checkpoint_hashes = {path.name: file_hash(path) for path in sorted(checkpoint.iterdir()) if path.is_file()}
    protocol = {
        "evaluation_identity": evaluation_identity("dp"),
        "scope": "test", "episode_ids": list(TEST_IDS), "steps": [selection["step"]],
        "seeds": list(SEEDS), "batch_size": args.batch_size, "stride": 1,
        "max_batches_per_episode": 0, "opening_threshold_action_units": 1.,
        "dataset_root": str(args.dataset_root.resolve()), "split_sha256": file_hash(split_path),
        "policy_config": json.loads((checkpoint / "config.json").read_text()),
        "training_normalizer_sha256": normalizer_hash, "action_names": names,
        "action_ranges": ranges.tolist(), "device": args.device, "python": platform.python_version(),
        "packages": {key: version(key) for key in ("lerobot", "torch", "diffusers", "av")},
        "gpu": torch.cuda.get_device_name(0), "selection": selection,
        "validation_report": str(args.validation_report.resolve()),
        "validation_report_sha256": file_hash(args.validation_report),
        "evaluator_sha256": file_hash(Path(__file__)),
        "unchanged_validation_helper_sha256": file_hash(Path(original.__file__)),
        "checkpoint_files_sha256": checkpoint_hashes,
        "determinism": "Same batch-specific RNG seeds; deterministic algorithms enabled, TF32 disabled",
    }
    validate_test_contract(validation, protocol, model_hash)
    protocol["dataset_files_sha256"] = dataset_fingerprint(args.dataset_root)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2, allow_nan=False)
    print(f"Frozen selection: {selection}; test episodes={TEST_IDS}", flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config.device = args.device
    policy = DiffusionPolicy.from_pretrained(str(checkpoint), config=config).to(args.device).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
                                        preprocessor_overrides={"device_processor": {"device": args.device}})
    datasets = {ep: LeRobotDataset(args.dataset_root.name, root=args.dataset_root, episodes=[ep],
                                  delta_timestamps=resolve_delta_timestamps(config, metadata),
                                  image_transforms=None, return_uint8=True, video_backend="pyav") for ep in TEST_IDS}
    if any(len(datasets[ep]) != TEST_LENGTHS[ep] for ep in TEST_IDS):
        raise ValueError("Unexpected test episode length")
    cp_result = {"step": selection["step"], "checkpoint": str(checkpoint),
                 "model_sha256": model_hash, "seeds": []}
    raw_checks = []
    for seed in SEEDS:
        overall = ActionMetrics(names, ranges, gripper)
        rows, durations = [], []
        for episode in TEST_IDS:
            row, metric, timing = evaluate_episode(
                policy, pre, post, datasets[episode], config, seed=seed, episode=episode,
                batch_size=args.batch_size, max_batches=0, threshold=1., names=names,
                ranges=ranges, gripper=gripper, device=args.device,
                raw_dir=args.output / "raw" / f"{selection['step']:06d}")
            raw_checks.append(verify_episode_coverage(row, TEST_LENGTHS[episode]))
            rows.append(row)
            overall.errors.extend(metric.errors)
            overall.opening_errors.extend(metric.opening_errors)
            durations.extend(timing)
            with (args.output / "progress.json").open("w") as handle:
                json.dump({"seed": seed, "finished_episode": episode,
                           "raw_files_verified": len(raw_checks)}, handle, indent=2)
        frame_count = sum(row["frames"] for row in rows)
        cp_result["seeds"].append({"seed": seed, "episodes": rows, "overall": {
            "frames": frame_count, **overall.summary(),
            "denoising_loss": sum(row["denoising_loss"] * row["frames"] for row in rows) / frame_count,
            "batch_inference_seconds_mean": float(np.mean(durations)),
            "batch_inference_seconds_p95": float(np.quantile(durations, .95)),
        }})
        if frame_count != 1612 or cp_result["seeds"][-1]["overall"]["valid_action_pairs"] != 12756:
            raise ValueError("Incomplete final test observation/action coverage")
        print(f"seed={seed} overall={cp_result['seeds'][-1]['overall']}", flush=True)
    if (dataset_fingerprint(args.dataset_root) != protocol["dataset_files_sha256"]
            or {path.name: file_hash(path) for path in sorted(checkpoint.iterdir()) if path.is_file()}
            != checkpoint_hashes):
        raise ValueError("Dataset or selected checkpoint changed during evaluation")
    result = {"complete": True, "protocol": protocol, "selection": selection,
              "results": [cp_result], "raw_integrity": raw_checks}
    write_report(args.output, result)
    print(f"DP final test complete; 3 seeds x 1612 observations; report={args.output / 'report.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
