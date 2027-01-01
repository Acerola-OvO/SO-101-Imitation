"""Trim stationary leading and trailing frames from drawer-edge demonstrations."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .splits import load_split, write_cleaned_split
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import DEFAULT_FEATURES


@dataclass(frozen=True)
class TrimBounds:
    """Half-open retained interval plus the detected motion endpoints."""

    start: int
    stop: int
    onset: int
    last_motion: int


def detect_motion_bounds(
    states: np.ndarray,
    *,
    baseline_frames: int = 15,
    arm_threshold_deg: float = 3.0,
    gripper_threshold_deg: float = 2.0,
    context_frames: int = 10,
) -> TrimBounds:
    """Detect motion relative to the stationary median pose at episode start."""

    states = np.asarray(states)
    if states.ndim != 2 or states.shape[1] != 6:
        raise ValueError(f"states must have shape (frames, 6), got {states.shape}")
    if states.shape[0] < baseline_frames:
        raise ValueError(
            f"episode has {states.shape[0]} frames, fewer than baseline_frames={baseline_frames}"
        )
    if baseline_frames <= 0 or context_frames < 0:
        raise ValueError("baseline_frames must be positive and context_frames must be nonnegative")
    if arm_threshold_deg <= 0 or gripper_threshold_deg <= 0:
        raise ValueError("motion thresholds must be positive")

    baseline_start = None
    baseline = None
    for window_start in range(states.shape[0] - baseline_frames + 1):
        window = states[window_start : window_start + baseline_frames]
        arm_range = np.max(np.ptp(window[:, :5], axis=0))
        gripper_range = np.ptp(window[:, 5])
        if arm_range < arm_threshold_deg and gripper_range < gripper_threshold_deg:
            baseline_start = window_start
            baseline = np.median(window, axis=0)
            break
    if baseline is None or baseline_start is None:
        raise ValueError(f"no stable {baseline_frames}-frame baseline found")

    baseline_stop = baseline_start + baseline_frames
    initial_arm_motion = np.max(np.abs(states[:, :5] - baseline[:5]), axis=1) >= arm_threshold_deg
    initial_gripper_motion = np.abs(states[:, 5] - baseline[5]) >= gripper_threshold_deg
    eligible = np.arange(states.shape[0]) >= baseline_stop
    motion_indices = np.flatnonzero((initial_arm_motion | initial_gripper_motion) & eligible)
    if motion_indices.size == 0:
        raise ValueError("no motion detected in episode")

    onset = int(motion_indices[0])
    final_baseline = np.median(states[-baseline_frames:], axis=0)
    final_arm_motion = np.max(np.abs(states[:, :5] - final_baseline[:5]), axis=1) >= arm_threshold_deg
    final_gripper_motion = np.abs(states[:, 5] - final_baseline[5]) >= gripper_threshold_deg
    final_motion_indices = np.flatnonzero(final_arm_motion | final_gripper_motion)
    last_motion = max(onset, int(final_motion_indices[-1]) if final_motion_indices.size else onset)
    return TrimBounds(
        start=max(0, onset - context_frames),
        stop=min(states.shape[0], last_motion + context_frames + 1),
        onset=onset,
        last_motion=last_motion,
    )


def _episode_ranges(dataset: LeRobotDataset) -> list[tuple[int, int, int]]:
    ranges: list[tuple[int, int, int]] = []
    for episode_index in range(dataset.meta.total_episodes):
        row = dataset.meta.episodes[episode_index]
        ranges.append(
            (
                episode_index,
                int(row["dataset_from_index"]),
                int(row["dataset_to_index"]),
            )
        )
    return ranges


def analyze_dataset(dataset: LeRobotDataset) -> list[dict[str, int]]:
    """Return deterministic trim records without decoding camera video."""

    states_dataset = dataset.select_columns("observation.state")
    records: list[dict[str, int]] = []
    for episode_index, start_index, stop_index in _episode_ranges(dataset):
        states = np.asarray(states_dataset[start_index:stop_index]["observation.state"], dtype=np.float32)
        try:
            bounds = detect_motion_bounds(states)
        except ValueError as exc:
            raise ValueError(f"episode {episode_index}: {exc}") from exc
        original_length = stop_index - start_index
        records.append(
            {
                "episode_index": episode_index,
                "original_length": original_length,
                "start": bounds.start,
                "stop": bounds.stop,
                "onset": bounds.onset,
                "last_motion": bounds.last_motion,
                "new_length": bounds.stop - bounds.start,
                "removed_leading": bounds.start,
                "removed_trailing": original_length - bounds.stop,
                "trailing_idle_frames": original_length - bounds.last_motion - 1,
            }
        )
    return records


def _writer_features(dataset: LeRobotDataset) -> dict[str, dict[str, Any]]:
    features = {
        key: copy.deepcopy(value)
        for key, value in dataset.meta.features.items()
        if key not in DEFAULT_FEATURES
    }
    for feature in features.values():
        if feature["dtype"] in {"image", "video"}:
            feature.pop("info", None)
    return features


def _frame_value(value: Any, feature: dict[str, Any]) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        expected_shape = tuple(feature["shape"])
        if feature["dtype"] in {"image", "video"} and value.ndim == 3:
            if tuple(value.shape) != expected_shape and tuple(value.shape[1:]) + (value.shape[0],) == expected_shape:
                value = value.permute(1, 2, 0)
        return value.numpy()
    return np.asarray(value) if feature["dtype"] not in {"string"} else value


def _write_trim_reports(output_root: Path, records: list[dict[str, int]]) -> None:
    meta_dir = output_root / "meta"
    json_path = meta_dir / "trim_report.json"
    csv_path = meta_dir / "trim_report.csv"
    json_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def rebuild_trimmed_dataset(
    source_root: Path,
    output_root: Path,
    source_repo_id: str,
    output_repo_id: str,
    split_path: Path,
    output_split_path: Path,
) -> list[dict[str, object]]:
    """Rebuild all 50 episodes using detected motion bounds."""

    if output_root.exists():
        raise FileExistsError(f"output dataset already exists: {output_root}")
    split = load_split(split_path, expected_dataset=source_repo_id)
    source = LeRobotDataset(source_repo_id, root=source_root, return_uint8=True)
    if source.meta.total_episodes != 50:
        raise ValueError(f"source dataset must contain 50 episodes, got {source.meta.total_episodes}")
    records = analyze_dataset(source)

    features = _writer_features(source)
    output = LeRobotDataset.create(
        repo_id=output_repo_id,
        root=output_root,
        fps=source.fps,
        robot_type=source.meta.robot_type,
        features=features,
        use_videos=bool(source.meta.video_keys),
    )

    episode_ranges = _episode_ranges(source)
    for record, (_, episode_start, _) in zip(records, episode_ranges, strict=True):
        for relative_index in range(int(record["start"]), int(record["stop"])):
            item = source[episode_start + relative_index]
            frame = {
                key: _frame_value(item[key], features[key])
                for key in features
            }
            frame["task"] = item["task"]
            output.add_frame(frame)
        output.save_episode()
    output.finalize()

    rebuilt = LeRobotDataset(output_repo_id, root=output_root)
    if rebuilt.meta.total_episodes != 50:
        raise RuntimeError(f"rebuilt dataset has {rebuilt.meta.total_episodes} episodes, expected 50")
    expected_frames = sum(int(record["new_length"]) for record in records)
    if len(rebuilt) != expected_frames:
        raise RuntimeError(f"rebuilt dataset has {len(rebuilt)} frames, expected {expected_frames}")
    actual_episode_ids = [int(rebuilt.meta.episodes[index]["episode_index"]) for index in range(50)]
    if actual_episode_ids != list(range(50)):
        raise RuntimeError(f"rebuilt episode IDs are not sequential: {actual_episode_ids}")

    _write_trim_reports(output_root, records)
    write_cleaned_split(split, output_split_path, output_repo_id)
    return records


def _summary(records: list[dict[str, int]]) -> dict[str, float | int]:
    onset = np.asarray([record["onset"] for record in records])
    trailing = np.asarray([record["trailing_idle_frames"] for record in records])
    return {
        "episodes": len(records),
        "original_frames": int(sum(record["original_length"] for record in records)),
        "clean_frames": int(sum(record["new_length"] for record in records)),
        "onset_min": int(onset.min()),
        "onset_median": float(np.median(onset)),
        "onset_max": int(onset.max()),
        "trailing_idle_min": int(trailing.min()),
        "trailing_idle_median": float(np.median(trailing)),
        "trailing_idle_max": int(trailing.max()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--source-repo-id", required=True)
    parser.add_argument("--output-repo-id")
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-split-file", type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.analyze_only:
        dataset = LeRobotDataset(args.source_repo_id, root=args.source_root, return_uint8=True)
        records = analyze_dataset(dataset)
    else:
        required = {
            "--output-root": args.output_root,
            "--output-repo-id": args.output_repo_id,
            "--output-split-file": args.output_split_file,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise SystemExit(f"Missing required arguments for rebuild: {', '.join(missing)}")
        records = rebuild_trimmed_dataset(
            source_root=args.source_root,
            output_root=args.output_root,
            source_repo_id=args.source_repo_id,
            output_repo_id=args.output_repo_id,
            split_path=args.split_file,
            output_split_path=args.output_split_file,
        )
    print(json.dumps(_summary(records), indent=2))


if __name__ == "__main__":
    main()
