#!/usr/bin/env python3
"""Aggregate LeRobot per-episode statistics for the fixed training split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drawer_edge_pipeline.splits import load_split
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.io_utils import write_stats
from lerobot.utils.utils import unflatten_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    info_path = args.dataset_root / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read dataset metadata {info_path}: {exc}") from exc

    expected_total = int(info.get("total_episodes", -1))
    split = load_split(
        args.split_file,
        expected_dataset=args.dataset_root.name,
        expected_total=expected_total,
    )

    episode_files = sorted((args.dataset_root / "meta" / "episodes").glob("*/*.parquet"))
    if not episode_files:
        raise SystemExit(f"No episode metadata found under {args.dataset_root}")

    table = pa.concat_tables([pq.read_table(path) for path in episode_files])
    rows = {int(row["episode_index"]): row for row in table.to_pylist()}
    missing = sorted(set(split.train) - rows.keys())
    if missing:
        raise SystemExit(f"Missing training episodes: {missing}")

    episode_stats = []
    total_frames = 0
    for episode_id in split.train:
        row = rows[episode_id]
        flat_stats = {
            key.removeprefix("stats/"): np.atleast_1d(np.asarray(value))
            for key, value in row.items()
            if key.startswith("stats/")
        }
        episode_stats.append(unflatten_dict(flat_stats))
        total_frames += int(row["length"])

    stats = aggregate_stats(episode_stats)
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_stats(stats, args.output_root)

    action_count = int(np.asarray(stats["action"]["count"]).item())
    if action_count != total_frames:
        raise SystemExit(f"Stats count mismatch: action={action_count}, frames={total_frames}")
    print(f"Wrote train-only stats: {len(split.train)} episodes, {total_frames} frames")


if __name__ == "__main__":
    main()
