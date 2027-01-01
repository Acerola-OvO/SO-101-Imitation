"""Evaluate only the validation-selected ACT checkpoint on the final test episodes."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch

from .splits import load_split
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


EXPECTED_TEST_EPISODES = (14, 46, 40, 25, 29)


def json_compatible(value: Any) -> Any:
    """Convert LeRobot config objects into stable JSON-compatible values."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return json_compatible(value.value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: json_compatible(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_compatible(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return json_compatible(value.to_dict())
    return str(value)


@dataclass
class MetricAccumulator:
    samples: int = 0
    total_loss_sum: float = 0.0
    l1_loss_sum: float = 0.0
    kld_loss_sum: float = 0.0

    def update(
        self,
        *,
        batch_size: int,
        total_loss: float,
        l1_loss: float,
        kld_loss: float,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.samples += batch_size
        self.total_loss_sum += total_loss * batch_size
        self.l1_loss_sum += l1_loss * batch_size
        self.kld_loss_sum += kld_loss * batch_size

    def mean(self) -> dict[str, float | int]:
        if self.samples == 0:
            raise ValueError("cannot compute metrics without samples")
        return {
            "samples": self.samples,
            "total_loss": self.total_loss_sum / self.samples,
            "l1_loss": self.l1_loss_sum / self.samples,
            "kld_loss": self.kld_loss_sum / self.samples,
        }


def _run_dir_for_checkpoint(checkpoint_dir: Path) -> Path:
    if checkpoint_dir.name != "pretrained_model" or checkpoint_dir.parent.parent.name != "checkpoints":
        raise ValueError(f"checkpoint path is not a LeRobot run checkpoint: {checkpoint_dir}")
    return checkpoint_dir.parents[2]


def _validate_winner(checkpoint_dir: Path) -> Path:
    run_dir = _run_dir_for_checkpoint(checkpoint_dir)
    ranking_path = run_dir / "reports" / "checkpoint_ranking.json"
    try:
        ranking = json.loads(ranking_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read validation ranking {ranking_path}: {exc}") from exc
    selected = Path(str(ranking.get("selected_checkpoint", "")))
    if selected.resolve() != checkpoint_dir.resolve():
        raise ValueError(
            f"requested checkpoint is not the validation-selected winner: requested={checkpoint_dir}, selected={selected}"
        )
    return run_dir


def _load_config_and_preprocessor(checkpoint_dir: Path, device: str):
    config = ACTConfig.from_pretrained(str(checkpoint_dir))
    config.device = device
    if config.chunk_size != 100:
        raise ValueError(f"expected ACT chunk_size=100, got {config.chunk_size}")
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=str(checkpoint_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return config, preprocessor


def _evaluate_episode(
    policy: ACTPolicy,
    preprocessor: Any,
    config: ACTConfig,
    dataset_root: Path,
    episode_id: int,
    *,
    batch_size: int,
) -> dict[str, float | int]:
    metadata = LeRobotDatasetMetadata(dataset_root.name, root=dataset_root)
    dataset = LeRobotDataset(
        dataset_root.name,
        root=dataset_root,
        episodes=[episode_id],
        delta_timestamps=resolve_delta_timestamps(config, metadata),
        image_transforms=None,
        return_uint8=True,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    accumulator = MetricAccumulator()
    policy.eval()
    with torch.inference_mode():
        for batch in dataloader:
            for camera_key in dataset.meta.camera_keys:
                if camera_key in batch and batch[camera_key].dtype == torch.uint8:
                    batch[camera_key] = batch[camera_key].to(dtype=torch.float32) / 255.0
            processed = preprocessor(batch)
            loss, loss_dict = policy.forward(processed)
            loss_dict = loss_dict or {}
            actual_batch_size = int(processed["observation.state"].shape[0])
            accumulator.update(
                batch_size=actual_batch_size,
                total_loss=float(loss.item()),
                l1_loss=float(loss_dict.get("l1_loss", 0.0)),
                kld_loss=float(loss_dict.get("kld_loss", 0.0)),
            )
    return accumulator.mean()


def evaluate_checkpoint(
    checkpoint_dir: Path,
    dataset_root: Path,
    split_path: Path,
    *,
    device: str = "cuda",
    batch_size: int = 8,
) -> dict[str, object]:
    """Evaluate the recorded winner on exactly the five fixed final-test episodes."""

    run_dir = _validate_winner(checkpoint_dir)
    split = load_split(split_path, expected_dataset=dataset_root.name)
    if split.test != EXPECTED_TEST_EPISODES:
        raise ValueError(
            f"split does not contain the fixed final-test episode order {list(EXPECTED_TEST_EPISODES)}: "
            f"got {list(split.test)}"
        )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for final offline evaluation")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    config, preprocessor = _load_config_and_preprocessor(checkpoint_dir, device)
    policy = ACTPolicy.from_pretrained(str(checkpoint_dir), config=config).to(device)
    overall = MetricAccumulator()
    episode_rows: list[dict[str, float | int]] = []
    for episode_id in split.test:
        metrics = _evaluate_episode(
            policy,
            preprocessor,
            config,
            dataset_root,
            episode_id,
            batch_size=batch_size,
        )
        episode_row = {"episode_id": episode_id, **metrics}
        episode_rows.append(episode_row)
        overall.update(
            batch_size=int(metrics["samples"]),
            total_loss=float(metrics["total_loss"]),
            l1_loss=float(metrics["l1_loss"]),
            kld_loss=float(metrics["kld_loss"]),
        )

    config_payload = json_compatible(config.to_dict() if hasattr(config, "to_dict") else vars(config))
    return {
        "checkpoint": str(checkpoint_dir),
        "run_dir": str(run_dir),
        "device": device,
        "batch_size": batch_size,
        "test_episode_ids": list(split.test),
        "policy_config": config_payload,
        "overall": overall.mean(),
        "episodes": episode_rows,
    }


def append_test_results(run_dir: Path, result: dict[str, object]) -> None:
    """Persist and print final-test metrics exactly once."""

    reports = run_dir / "reports"
    json_path = reports / "final_test_metrics.json"
    csv_path = reports / "final_test_metrics.csv"
    report_path = reports / "report.md"
    if json_path.exists() or csv_path.exists():
        raise FileExistsError(f"final offline test results already exist under {reports}")
    if not report_path.is_file():
        raise FileNotFoundError(f"training report missing: {report_path}")

    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    overall = dict(result["overall"])
    csv_rows = [{"scope": "overall", "episode_id": "", **overall}]
    for episode in result["episodes"]:
        csv_rows.append({"scope": "episode", **episode})
    fieldnames = ["scope", "episode_id", "samples", "total_loss", "l1_loss", "kld_loss"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    markdown = [
        "## Final offline test",
        "",
        f"Checkpoint: `{result['checkpoint']}`",
        "",
        f"Episodes: `{result['test_episode_ids']}`",
        "",
        "| Scope | Episode | Samples | Total loss | L1 loss | KL loss |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Overall | — | {overall['samples']} | {overall['total_loss']:.4f} | "
        f"{overall['l1_loss']:.4f} | {overall['kld_loss']:.4f} |",
    ]
    for row in result["episodes"]:
        markdown.append(
            f"| Episode | {row['episode_id']} | {row['samples']} | {row['total_loss']:.4f} | "
            f"{row['l1_loss']:.4f} | {row['kld_loss']:.4f} |"
        )
    markdown.append("")
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(markdown))

    print("Final offline test (winner only):")
    print(f"checkpoint: {result['checkpoint']}")
    print(f"episodes: {result['test_episode_ids']}")
    print(
        f"overall: samples={overall['samples']} total_loss={overall['total_loss']:.4f} "
        f"l1_loss={overall['l1_loss']:.4f} kld_loss={overall['kld_loss']:.4f}"
    )
    print(f"saved: {json_path}")
    print(f"saved: {csv_path}")


def check_checkpoint(checkpoint_dir: Path, device: str) -> None:
    config, preprocessor = _load_config_and_preprocessor(checkpoint_dir, device)
    print(f"Checkpoint config loaded: type=act chunk_size={config.chunk_size} device={device}")
    print(f"Input features: {sorted(config.input_features)}")
    print(f"Preprocessor steps: {len(preprocessor.steps)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_only:
        check_checkpoint(args.checkpoint, args.device)
        return
    if args.dataset_root is None or args.split_file is None:
        raise SystemExit("--dataset-root and --split-file are required unless --check-only is used")
    result = evaluate_checkpoint(
        args.checkpoint,
        args.dataset_root,
        args.split_file,
        device=args.device,
        batch_size=args.batch_size,
    )
    append_test_results(_run_dir_for_checkpoint(args.checkpoint), result)


if __name__ == "__main__":
    main()
