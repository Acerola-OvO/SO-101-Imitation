"""Validation-only DP action evaluation. Never imports or connects robot hardware."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .splits import load_split
from .artifacts import (
    evaluation_identity, file_hash, write_metrics_csv,
)
from .dataset_contract import TEST_IDS, VAL_IDS, action_names, saved_action_ranges, validation_ids
from .metrics import ActionMetrics


def aligned_targets(action, pad, n_obs, n_action, gripper, threshold):
    """DP horizon starts in the past; predictions start at n_obs - 1."""
    start, end = n_obs - 1, n_obs - 1 + n_action
    if start < 1 or end > action.shape[1] or pad.shape != action.shape[:2]:
        raise ValueError("Invalid DP action/padding window")
    target = action[:, start:end]
    valid = ~pad[:, start:end].bool()
    opening = ((target[:, :, gripper] - action[:, start - 1:end - 1, gripper]) >= threshold)
    opening &= valid & ~pad[:, start - 1:end - 1].bool()
    return target, valid, opening


def batch_seed(seed: int, episode: int, batch: int, stage: str) -> int:
    text = f"{seed}:{episode}:{batch}:{stage}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "big")


def seed_rng(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def evaluate_episode(policy, pre, post, dataset, config, *, seed, episode, batch_size,
                     max_batches, threshold, names, ranges, gripper, device, raw_dir):
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    metrics = ActionMetrics(names, ranges, gripper)
    loss_sum, samples = 0., 0
    durations, predictions, targets, masks, openings, frames = [], [], [], [], [], []
    policy.eval()
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            target, valid, opening = aligned_targets(batch["action"], batch["action_is_pad"],
                                                      config.n_obs_steps, config.n_action_steps, gripper, threshold)
            target, valid, opening = target.numpy().copy(), valid.numpy().copy(), opening.numpy().copy()
            if not torch.all(batch["episode_index"] == episode):
                raise ValueError("Unexpected episode in dataloader")
            frames.append(batch["frame_index"].numpy().copy())
            for key in config.image_features:
                if batch[key].dtype == torch.uint8:
                    batch[key] = batch[key].float() / 255.
            processed = pre(batch)
            seed_rng(batch_seed(seed, episode, batch_index, "loss"))
            loss, _ = policy.forward(processed)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite denoising loss")
            size = processed["observation.state"].shape[0]
            loss_sum += float(loss) * size
            samples += size
            policy.reset()  # Offline batches must never enter the online action queue.
            observations = {key: processed[key] for key in config.input_features}
            seed_rng(batch_seed(seed, episode, batch_index, "sample"))
            synchronize(device)
            started = time.perf_counter()
            predicted = policy.predict_action_chunk(observations)
            synchronize(device)
            durations.append(time.perf_counter() - started)
            predicted = post(predicted).detach().cpu().numpy()
            metrics.update(predicted, target, valid, opening)
            predictions.append(predicted)
            targets.append(target)
            masks.append(valid)
            openings.append(opening)
            if batch_index % 20 == 0:
                print(f"episode={episode} seed={seed} batches={batch_index + 1}/{len(loader)}", flush=True)
    if not samples:
        raise ValueError("Empty evaluation dataset")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"seed_{seed}_episode_{episode}.npz"
    with raw_path.open("xb") as handle:
        np.savez_compressed(handle, frame_index=np.concatenate(frames), predicted=np.concatenate(predictions),
                            target=np.concatenate(targets), valid=np.concatenate(masks),
                            demonstration_opening=np.concatenate(openings))
    return {
        "episode_id": episode, "seed": seed, "frames": samples,
        "denoising_loss": loss_sum / samples, **metrics.summary(),
        "batch_inference_seconds_mean": float(np.mean(durations)),
        "batch_inference_seconds_p95": float(np.quantile(durations, .95)),
        "raw_predictions": str(raw_path),
    }, metrics, durations


def write_report(root: Path, result: dict):
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / "metrics.json", root / "metrics.csv", root / "report.md"]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Refusing to overwrite report: {root}")
    with paths[0].open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
    columns = ["checkpoint_step", "seed", "scope", "episode_id", "frames", "denoising_loss",
               "normalized_mae", "gripper_mae", "opening_action_pairs", "opening_gripper_mae",
               "opening_gripper_signed_error", "batch_inference_seconds_mean", "batch_inference_seconds_p95"]
    write_metrics_csv(paths[1], result["results"], columns)
    lines = ["# DP 离线验证集评估", "", f"所有请求条件均全帧覆盖：{result['complete']}", "",
             "这是示范观察条件下的开环动作误差，不是闭环成功率，也未使用最终测试集。", "",
             "| Checkpoint | 去噪 loss（种子均值） | 范围归一化 MAE（均值 ± SD） | 夹爪 MAE |",
             "|---|---:|---:|---:|"]
    for cp in result["results"]:
        overall = [run["overall"] for run in cp["seeds"]]
        values = [row["normalized_mae"] for row in overall]
        lines.append(f"| {cp['step']} | {np.mean([r['denoising_loss'] for r in overall]):.6f} | "
                     f"{np.mean(values):.6f} ± {np.std(values):.6f} | {np.mean([r['gripper_mae'] for r in overall]):.4f} |")
    lines.extend(["", "- MAE 原始单位是录制数据中的 action 单位，不是毫米或物体位姿误差。",
                  "- 范围归一化 MAE = 各维绝对误差 / 训练集各维 max-min，然后对有效动作对与维度取平均。",
                  "- 排除补齐未来；初始观察按 LeRobot 重复首帧。重叠窗口会重复计入同一未来帧。",
                  "- 打开阶段：示范夹爪相邻指令增加达到固定阈值；包含所有打开动作，不自动判定 B 点释放。",
                  "- 打开阶段 signed error = 预测 - 示范；负值表示预测开口小于示范。",
                  "- 去噪 loss 保留模型原有 padding 设置，因此与屏蔽补齐后的动作误差是不同指标。",
                  "- 耗时为服务器批量模型采样（含编码、100 次去噪），不含解码/处理器，不等于 Mac 单步控制延迟。",
                  "- seeds 的 SD 为总体标准差（ddof=0），不是置信区间。不要据此宣称实机模型最优。", ""])
    with paths[2].open("x") as handle:
        handle.write("\n".join(lines))


def evaluate(args):
    from importlib.metadata import version
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    if args.batch_size < 1 or args.max_batches < 0 or args.opening_threshold <= 0:
        raise ValueError("Invalid batch size, max batches or opening threshold")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.steps)) != len(args.steps):
        raise ValueError("Duplicate seed/checkpoint")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    split_path = args.dataset_root / "meta/split.json"
    split = load_split(split_path, expected_dataset=args.dataset_root.name)
    episodes = validation_ids(split.to_dict())
    metadata = LeRobotDatasetMetadata(args.dataset_root.name, root=args.dataset_root)
    names = action_names(metadata)
    gripper = names.index("gripper.pos")
    checkpoints, baseline, normalizer_hash = [], None, None
    for step in args.steps:
        cp = args.run_dir / "checkpoints" / f"{step:06d}" / "pretrained_model"
        config = DiffusionConfig.from_pretrained(str(cp))
        if (config.horizon, config.n_obs_steps, config.n_action_steps,
            config.noise_scheduler_type, config.num_inference_steps) != (16, 2, 8, "DDPM", 100):
            raise ValueError("Keep the trained DP 16/2/8 DDPM100 inference configuration")
        ranges, stats_hash = saved_action_ranges(cp)
        payload = json.loads((cp / "config.json").read_text())
        if baseline is not None and (payload != baseline or stats_hash != normalizer_hash):
            raise ValueError("Checkpoints must have identical config and training normalization")
        baseline, normalizer_hash = payload, stats_hash
        checkpoints.append((step, cp, config, ranges))
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "evaluation_identity": evaluation_identity("dp"),
        "scope": "validation_only", "validation_ids": episodes, "excluded_test_ids": list(split.test),
        "dataset_root": str(args.dataset_root.resolve()), "split_sha256": file_hash(split_path),
        "steps": args.steps, "seeds": args.seeds, "batch_size": args.batch_size,
        "stride": 1, "max_batches_per_episode": args.max_batches,
        "opening_threshold_action_units": args.opening_threshold,
        "policy_config": baseline, "training_normalizer_sha256": normalizer_hash,
        "action_names": names, "action_ranges": checkpoints[0][3].tolist(),
        "device": args.device, "python": platform.python_version(),
        "packages": {key: version(key) for key in ("lerobot", "torch", "diffusers", "av")},
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        "determinism": "Same batch-specific RNG seeds; deterministic algorithms enabled, TF32 disabled",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    results = []
    for step, checkpoint, config, ranges in checkpoints:
        print(f"Loading checkpoint {step}", flush=True)
        config.device = args.device
        policy = DiffusionPolicy.from_pretrained(str(checkpoint), config=config).to(args.device).eval()
        pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
                                            preprocessor_overrides={"device_processor": {"device": args.device}})
        datasets = {ep: LeRobotDataset(args.dataset_root.name, root=args.dataset_root, episodes=[ep],
                                     delta_timestamps=resolve_delta_timestamps(config, metadata),
                                     image_transforms=None, return_uint8=True, video_backend="pyav") for ep in episodes}
        cp_result = {"step": step, "checkpoint": str(checkpoint),
                     "model_sha256": file_hash(checkpoint / "model.safetensors"), "seeds": []}
        for seed in args.seeds:
            overall = ActionMetrics(names, ranges, gripper)
            rows, durations = [], []
            for ep in episodes:
                row, metric, timing = evaluate_episode(
                    policy, pre, post, datasets[ep], config, seed=seed, episode=ep,
                    batch_size=args.batch_size, max_batches=args.max_batches, threshold=args.opening_threshold,
                    names=names, ranges=ranges, gripper=gripper, device=args.device,
                    raw_dir=args.output / "raw" / f"{step:06d}")
                rows.append(row)
                overall.errors.extend(metric.errors)
                overall.opening_errors.extend(metric.opening_errors)
                durations.extend(timing)
            frame_count = sum(row["frames"] for row in rows)
            cp_result["seeds"].append({"seed": seed, "episodes": rows, "overall": {
                "frames": frame_count, **overall.summary(),
                "denoising_loss": sum(row["denoising_loss"] * row["frames"] for row in rows) / frame_count,
                "batch_inference_seconds_mean": float(np.mean(durations)),
                "batch_inference_seconds_p95": float(np.quantile(durations, .95)),
            }})
            (args.output / "progress.json").write_text(json.dumps({"checkpoint": step, "seed": seed,
                                                                  "completed": cp_result}, indent=2))
            print(f"checkpoint={step} seed={seed} normalized_mae={cp_result['seeds'][-1]['overall']['normalized_mae']:.6f}", flush=True)
        results.append(cp_result)
        del policy, pre, post, datasets
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    result = {"complete": args.max_batches == 0, "protocol": protocol, "results": results}
    write_report(args.output, result)
    print(f"Evaluation finished; report={args.output / 'report.md'}; final test unused", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[30000, 40000, 50000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260930, 20260931, 20260932])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0, help="Per episode; 0=full evaluation, >0=smoke only")
    parser.add_argument("--opening-threshold", type=float, default=1., help="Recorded gripper action units; not release success")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
