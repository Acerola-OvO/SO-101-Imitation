"""SmolVLA action evaluation: validation selection, then a frozen held-out test.

No robot imports, training updates, processor-stat recomputation, or weight writes.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from .evaluate_diffusion import (
    batch_seed, seed_rng, synchronize,
)
from .splits import load_split
from .artifacts import (
    evaluation_identity, file_hash, require_evaluation_identity, write_metrics_csv,
)
from .dataset_contract import TEST_IDS, VAL_IDS, action_names, saved_action_ranges
from .metrics import ActionMetrics

STEPS = [5000, 10000, 15000, 20000]
SEEDS = [20260930, 20260931, 20260932]
TASK = "Approach the drawer edge, grasp it, release it, and return to the initial pose."
CAMERAS = {"observation.images.top": "observation.images.camera1",
           "observation.images.wrist": "observation.images.camera2"}
REPO = "Acerola0v0/smolvla_v1_0"
REVISION = "60e01e7970c7485ec417d46a64202d6abc67aeb0"
LENGTHS = {"validation": {26: 375, 32: 319, 47: 314, 19: 312, 43: 354},
           "test": {14: 300, 46: 313, 40: 320, 25: 347, 29: 332}}


def aligned_targets(action, pad, gripper, threshold):
    """SmolVLA n_obs=1 labels start at t, not DP's past observation offset.

    Opening uses adjacent *demonstration actions*. Step zero has no preceding
    action in this window and is excluded from this supplementary phase metric.
    """
    if action.ndim != 3 or pad.shape != action.shape[:2] or threshold <= 0:
        raise ValueError("Invalid SmolVLA action/padding window")
    valid = ~pad.bool()
    opening = torch.zeros_like(valid)
    opening[:, 1:] = (action[:, 1:, gripper] - action[:, :-1, gripper]) >= threshold
    opening[:, 1:] &= valid[:, 1:] & valid[:, :-1]
    return action, valid, opening


def observations_only(processed):
    # Language tokens/masks are not listed in config.input_features, but are
    # mandatory inputs. Never pass teacher actions into action generation.
    return {key: value for key, value in processed.items() if key.startswith("observation.")}


def choose_validation_winner(report):
    protocol = report["protocol"]
    if (not report.get("complete") or protocol.get("scope") != "validation"
            or protocol.get("episode_ids") != VAL_IDS or protocol.get("seeds") != SEEDS
            or protocol.get("action_windows") != [1, 8, 50]
            or protocol.get("stride") != 1 or protocol.get("max_batches_per_episode") != 0
            or sorted(cp["step"] for cp in report["results"]) != STEPS):
        raise ValueError("Selection requires complete four-checkpoint, three-seed validation")
    ranked = []
    for cp in report["results"]:
        if [row["seed"] for row in cp["seeds"]] != SEEDS:
            raise ValueError("Incomplete sampling seeds")
        values = []
        for row in cp["seeds"]:
            metric = row["overall"]
            value = metric["normalized_mae"]
            if metric["frames"] != 1674 or metric["valid_action_pairs"] != 77575 or not np.isfinite(value):
                raise ValueError("Incomplete/nonfinite validation action metrics")
            episodes = row.get("episodes", [])
            if [ep["episode_id"] for ep in episodes] != VAL_IDS:
                raise ValueError("Incomplete episode coverage")
            for ep in episodes:
                length = LENGTHS["validation"][ep["episode_id"]]
                if ep["frames"] != length or ep["valid_action_pairs"] != length * 50 - 1225:
                    raise ValueError("Incomplete episode action window coverage")
            values.append(value)
        ranked.append((float(np.mean(values)), cp["step"], cp["model_sha256"]))
    score, step, digest = min(ranked)
    return {"step": step, "model_sha256": digest, "validation_normalized_mae": score,
            "rule": "minimum three-seed mean valid full-50-step range-normalized MAE; tie earlier step"}


def validate_test_contract(validation, protocol):
    choose_validation_winner(validation)
    require_evaluation_identity(validation, protocol, "smolvla")
    keys = ["seeds", "batch_size", "opening_threshold", "dataset_sha256", "split_sha256",
            "normalizer_sha256", "model_revision", "action_windows", "evaluator_sha256",
            "metric_helper_sha256", "model_manifest_sha256", "policy_config", "action_names",
            "action_ranges", "packages", "vlm_assets_sha256"]
    if any(validation["protocol"].get(key) != protocol.get(key) for key in keys):
        raise ValueError("Final test must preserve the validation evaluation contract")


def write_json_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def cache_observations(dataset):
    """Decode unmodified uint8 observations once; collation creates new batches.

    The fixed validation set needs about 3 GiB of image RAM. This cache changes
    neither frame order nor data; avoids re-decoding the same videos 12 times.
    """
    samples = []
    for index in range(len(dataset)):
        samples.append(dataset[index])
        if index % 100 == 0:
            print(f"cache observations={index + 1}/{len(dataset)}", flush=True)
    return samples


def vlm_asset_hashes():
    from huggingface_hub.constants import HF_HUB_CACHE
    cache = Path(HF_HUB_CACHE) / "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    revision = (cache / "refs/main").read_text().strip()
    root = cache / "snapshots" / revision
    files = {str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.suffix in {".json", ".txt", ".model"}}
    if not files or "config.json" not in files or "tokenizer.json" not in files:
        raise ValueError("VLM configuration/tokenizer must already be cached")
    return {"repo": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "revision": revision, "files": files}


def evaluate_episode(policy, pre, post, dataset, config, *, seed, episode, batch_size,
                     max_batches, threshold, names, ranges, gripper, device, raw_dir):
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=0, drop_last=False)
    windows = sorted(set([1, min(8, config.chunk_size), config.chunk_size]))
    metrics = {window: ActionMetrics(names, ranges, gripper) for window in windows}
    loss_sum, valid_pairs, frames = 0., 0, 0
    durations, predictions, targets, masks, openings, indices = [], [], [], [], [], []
    policy.eval()
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if max_batches and index >= max_batches:
                break
            if not torch.all(batch["episode_index"] == episode) or any(t != TASK for t in batch["task"]):
                raise ValueError("Unexpected episode/task in evaluation batch")
            target, valid, opening = aligned_targets(batch["action"], batch["action_is_pad"], gripper, threshold)
            target, valid, opening = (x.numpy().copy() for x in (target, valid, opening))
            if target.shape[1:] != (config.chunk_size, 6):
                raise ValueError("Unexpected action chunk shape")
            for key in CAMERAS:
                if key in batch and batch[key].dtype == torch.uint8:
                    batch[key] = batch[key].float() / 255.
            indices.append(batch["frame_index"].numpy().copy())
            processed = pre(batch)
            seed_rng(batch_seed(seed, episode, index, "loss"))
            policy.reset()
            loss, _ = policy.forward(processed)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite flow-matching loss")
            # LeRobot SmolVLA scalar loss divides by valid time/action entries.
            count = int(valid.sum())
            loss_sum += float(loss) * count
            valid_pairs += count
            frames += len(target)
            policy.reset()
            seed_rng(batch_seed(seed, episode, index, "sample"))
            synchronize(device)
            started = time.perf_counter()
            predicted = policy.predict_action_chunk(observations_only(processed))
            synchronize(device)
            durations.append(time.perf_counter() - started)
            predicted = post(predicted).detach().cpu().numpy()
            for window, metric in metrics.items():
                metric.update(predicted[:, :window], target[:, :window], valid[:, :window], opening[:, :window])
            predictions.append(predicted)
            targets.append(target)
            masks.append(valid)
            openings.append(opening)
            if index % 40 == 0:
                print(f"episode={episode} seed={seed} batches={index + 1}/{len(loader)}", flush=True)
    if not frames or not valid_pairs:
        raise ValueError("Empty evaluation")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"seed_{seed}_episode_{episode}.npz"
    with raw_path.open("xb") as handle:
        np.savez_compressed(handle, frame_index=np.concatenate(indices), predicted=np.concatenate(predictions),
                            target=np.concatenate(targets), valid=np.concatenate(masks),
                            demonstration_opening=np.concatenate(openings))
    return {"episode_id": episode, "seed": seed, "frames": frames,
            "flow_matching_loss": loss_sum / valid_pairs, **metrics[config.chunk_size].summary(),
            "windows": {str(k): v.summary() for k, v in metrics.items()},
            "batch_inference_seconds_mean": float(np.mean(durations)),
            "batch_inference_seconds_p95": float(np.quantile(durations, .95)),
            "batch_inference_seconds": durations,
            "raw_predictions": str(raw_path), "raw_sha256": file_hash(raw_path)}


def aggregate_episodes(rows, raw_dir, names, ranges, gripper):
    """Pool actual valid action pairs, never unweighted episode or batch means."""
    metrics = {window: ActionMetrics(names, ranges, gripper) for window in [1, 8, 50]}
    durations = []
    for row in rows:
        with np.load(row["raw_predictions"]) as raw:
            for window, metric in metrics.items():
                metric.update(raw["predicted"][:, :window], raw["target"][:, :window],
                              raw["valid"][:, :window], raw["demonstration_opening"][:, :window])
        durations.extend(row["batch_inference_seconds"])
    pairs = sum(row["valid_action_pairs"] for row in rows)
    return {"frames": sum(row["frames"] for row in rows), **metrics[50].summary(),
            "flow_matching_loss": sum(row["flow_matching_loss"] * row["valid_action_pairs"] for row in rows) / pairs,
            "windows": {str(k): v.summary() for k, v in metrics.items()},
            "batch_inference_seconds_mean": float(np.mean(durations)),
            "batch_inference_seconds_p95": float(np.quantile(durations, .95))}


def verify_artifacts(model_root, dataset_root):
    manifest = json.loads((model_root / "file_manifest.json").read_text())
    if manifest["repo_id"] != REPO:
        raise ValueError("Unexpected Hub model repository")
    for name, expected in manifest["files"].items():
        if name.startswith("checkpoints/"):
            path = model_root / name
            if path.stat().st_size != expected["size"] or file_hash(path) != expected["sha256"]:
                raise ValueError(f"Downloaded artifact differs from pinned upload manifest: {name}")
    contract = json.loads((model_root / "reports/training_contract.json").read_text())
    prefix = f"outputs/datasets/{dataset_root.name}/"
    source_hashes = {name[len(prefix):]: digest for name, digest in contract["source_sha256"].items()
                     if name.startswith(prefix)}
    if not source_hashes or not any(name.startswith("videos/") for name in source_hashes):
        raise ValueError("Missing full recording provenance")
    for relative, expected in source_hashes.items():
        if file_hash(dataset_root / relative) != expected:
            raise ValueError(f"Dataset changed since training: {relative}")
    return source_hashes


def write_tables(output, result):
    columns = ["checkpoint_step", "seed", "scope", "episode_id", "frames", "valid_action_pairs",
               "flow_matching_loss", "normalized_mae", "gripper_mae", "opening_action_pairs",
               "opening_gripper_mae", "opening_gripper_signed_error",
               "batch_inference_seconds_mean", "batch_inference_seconds_p95"]
    write_metrics_csv(output / "metrics.csv", result["results"], columns, episode_seed_from_run=True)
    lines = [f"# SmolVLA offline {result['protocol']['scope']}", "",
             "开环示范观测条件下的动作误差，不是闭环成功率。", "",
             "| Step | Flow loss | Full-50 range-normalized MAE (mean ± SD) | Gripper MAE |",
             "|---:|---:|---:|---:|"]
    for cp in result["results"]:
        values = [r["overall"] for r in cp["seeds"]]
        maes = [r["normalized_mae"] for r in values]
        lines.append(f"| {cp['step']} | {np.mean([r['flow_matching_loss'] for r in values]):.6f} | "
                     f"{np.mean(maes):.6f} ± {np.std(maes):.6f} | {np.mean([r['gripper_mae'] for r in values]):.4f} |")
    lines.extend(["", "- 全部 50 步有效动作对按数量加权；另存第 1 步和前 8 步指标。",
                  "- 排除未来 padding；重叠预测窗口不是独立试验。",
                  "- Opening 是窗口内相邻示范夹爪 action 增加 ≥1；第 0 步不参与，不能自动识别成功释放。",
                  "- Flow loss 按有效动作对加权；与训练时日志窗口/验证批次平均不是同一汇总口径。",
                  "- 三采样种子总体 SD（ddof=0）不是置信区间或跨训练种子误差。",
                  "- CUDA 批量采样耗时不含视频解码/处理器，不等于 Mac 单步控制时延。", ""])
    with (output / "report.md").open("x") as handle:
        handle.write("\n".join(lines))


def evaluate(args):
    # All policy weights are downloaded beforehand. Freeze the cached VLM
    # config/tokenizer during evaluation instead of following remote main.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import pyarrow.parquet as pq

    if args.output.exists():
        raise FileExistsError(f"Use a new report directory: {args.output}")
    if args.batch_size != 8 or args.max_batches < 0 or args.opening_threshold != 1.:
        raise ValueError("Keep the approved batch=8 and opening threshold=1 protocol")
    if args.model_revision != REVISION:
        raise ValueError("Evaluate the approved pinned Hub revision")
    if not args.max_batches and (args.seeds != SEEDS or args.steps != STEPS):
        raise ValueError("Full evaluation requires all four checkpoints and three seeds")
    if args.scope == "test" and (args.max_batches or not args.validation_report):
        raise ValueError("Final test requires a complete frozen validation report")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    split_path = args.dataset_root / "meta/split.json"
    split = load_split(split_path, expected_dataset=args.dataset_root.name)
    if list(split.val) != VAL_IDS or list(split.test) != TEST_IDS:
        raise ValueError("Keep the fixed validation/test episode partition")
    tasks = pq.read_table(args.dataset_root / "meta/tasks.parquet").to_pylist()
    if len(tasks) != 1 or tasks[0].get("task") != TASK:
        raise ValueError("Unexpected dataset language task")
    metadata = LeRobotDatasetMetadata(args.dataset_root.name, root=args.dataset_root)
    names = action_names(metadata)
    gripper = names.index("gripper.pos")
    source_hashes = verify_artifacts(args.model_root, args.dataset_root)
    checkpoints, baseline, stats_hash = {}, None, None
    for step in STEPS:
        checkpoint = args.model_root / "checkpoints" / f"{step:06d}"
        config = SmolVLAConfig.from_pretrained(str(checkpoint))
        if (config.chunk_size, config.n_action_steps, config.n_obs_steps, config.num_steps,
                config.empty_cameras, config.load_vlm_weights) != (50, 50, 1, 10, 0, False):
            raise ValueError("Keep the trained 50/50/1, flow10, two-camera policy")
        if set(config.image_features) != set(CAMERAS.values()):
            raise ValueError("Incorrect policy camera slots")
        pipeline = json.loads((checkpoint / "policy_preprocessor.json").read_text())
        renames = [p["config"]["rename_map"] for p in pipeline["steps"]
                   if p["registry_name"] == "rename_observations_processor"]
        if renames != [CAMERAS]:
            raise ValueError("Saved camera mapping differs from training")
        ranges, digest = saved_action_ranges(checkpoint)
        payload = json.loads((checkpoint / "config.json").read_text())
        if baseline is not None and (payload != baseline or digest != stats_hash):
            raise ValueError("Candidate config/train-only statistics differ")
        baseline, stats_hash = payload, digest
        checkpoints[step] = (checkpoint, config, ranges)
    protocol = {"evaluation_identity": evaluation_identity("smolvla"),
                "scope": args.scope, "episode_ids": VAL_IDS if args.scope == "validation" else TEST_IDS,
                "seeds": args.seeds, "steps": args.steps, "batch_size": args.batch_size,
                "stride": 1, "max_batches_per_episode": args.max_batches,
                "opening_threshold": args.opening_threshold, "action_windows": [1, 8, 50],
                "dataset_root": str(args.dataset_root.resolve()), "dataset_sha256": source_hashes,
                "split_sha256": file_hash(split_path), "normalizer_sha256": stats_hash,
                "model_repo": REPO, "model_revision": args.model_revision,
                "model_manifest_sha256": file_hash(args.model_root / "file_manifest.json"),
                "evaluator_sha256": file_hash(Path(__file__)),
                "metric_helper_sha256": file_hash(Path(__file__).with_name("evaluate_diffusion.py")),
                "policy_config": baseline, "action_names": names,
                "action_ranges": ranges.tolist(), "device": args.device,
                "python": platform.python_version(),
                "packages": {key: version(key) for key in ["lerobot", "torch", "transformers", "av", "huggingface-hub"]},
                "vlm_assets_sha256": vlm_asset_hashes(),
                "observation_cache": "unmodified uint8 samples in CPU RAM; default collation; no disk data writes",
                "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
                "determinism": "batch-specific separate loss/sample seeds, deterministic algorithms; TF32 off"}
    steps = args.steps
    selection = None
    if args.scope == "test":
        validation = json.loads(args.validation_report.read_text())
        validate_test_contract(validation, protocol)
        selection = choose_validation_winner(validation)
        steps = [selection["step"]]
        if file_hash(checkpoints[steps[0]][0] / "model.safetensors") != selection["model_sha256"]:
            raise ValueError("Selected model changed since validation")
        protocol.update({"steps": steps, "selection": selection,
                         "validation_report_sha256": file_hash(args.validation_report)})
    args.output.mkdir(parents=True, exist_ok=False)
    write_json_new(args.output / "protocol.json", protocol)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    # Cached samples are shared across checkpoint/seeds; each DataLoader batch
    # is independently collated, so preprocessing cannot mutate the cache.
    source_config = checkpoints[STEPS[0]][1]
    datasets = {}
    for ep in protocol["episode_ids"]:
        source = LeRobotDataset(args.dataset_root.name, root=args.dataset_root, episodes=[ep],
                               delta_timestamps=resolve_delta_timestamps(source_config, metadata),
                               image_transforms=None, return_uint8=True, video_backend="pyav")
        if len(source) != LENGTHS[args.scope][ep]:
            raise ValueError("Unexpected fixed dataset episode length")
        # Smoke only needs its first batch; avoid decoding unused observations.
        if args.max_batches:
            source = torch.utils.data.Subset(source, range(min(len(source), args.max_batches * args.batch_size)))
        datasets[ep] = cache_observations(source)
    results = []
    for step in steps:
        checkpoint, config, ranges = checkpoints[step]
        config.device = args.device
        print(f"Loading checkpoint {step}", flush=True)
        policy = SmolVLAPolicy.from_pretrained(str(checkpoint), config=config, strict=True).to(args.device).eval()
        pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
                                            preprocessor_overrides={"device_processor": {"device": args.device}})
        candidate = {"step": step, "model_sha256": file_hash(checkpoint / "model.safetensors"), "seeds": []}
        for seed in args.seeds:
            rows = [evaluate_episode(policy, pre, post, datasets[ep], config, seed=seed, episode=ep,
                                     batch_size=args.batch_size, max_batches=args.max_batches,
                                     threshold=args.opening_threshold, names=names, ranges=ranges,
                                     gripper=gripper, device=args.device,
                                     raw_dir=args.output / "raw" / f"{step:06d}")
                    for ep in protocol["episode_ids"]]
            overall = aggregate_episodes(rows, args.output, names, ranges, gripper)
            candidate["seeds"].append({"seed": seed, "episodes": rows, "overall": overall})
            write_json_new(args.output / f"progress_{step:06d}_{seed}.json", candidate)
            print(f"checkpoint={step} seed={seed} normalized_mae={overall['normalized_mae']:.6f}", flush=True)
        results.append(candidate)
        del policy, pre, post
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    result = {"complete": args.max_batches == 0, "protocol": protocol, "results": results}
    if result["complete"]:
        expected_frames = 1674 if args.scope == "validation" else 1612
        if any(r["overall"]["frames"] != expected_frames for cp in results for r in cp["seeds"]):
            raise ValueError("Evaluation did not cover every requested observation")
        for cp in results:
            for run in cp["seeds"]:
                for ep in run["episodes"]:
                    length = LENGTHS[args.scope][ep["episode_id"]]
                    if ep["valid_action_pairs"] != length * 50 - 1225:
                        raise ValueError("Evaluation did not cover every valid future action pair")
        result["selection"] = choose_validation_winner(result) if args.scope == "validation" else selection
    if vlm_asset_hashes() != protocol["vlm_assets_sha256"]:
        raise ValueError("Cached VLM dependency changed during evaluation")
    write_json_new(args.output / "metrics.json", result)
    write_tables(args.output, result)
    print(f"Evaluation finished: {args.output}; scope={args.scope}, complete={result['complete']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-revision", default=REVISION)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=["validation", "test"], default="validation")
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--steps", type=int, nargs="+", default=STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--opening-threshold", type=float, default=1.)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0, help="Per-episode smoke limit; never usable for selection")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
