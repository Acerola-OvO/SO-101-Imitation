"""Validated episode split manifests for the drawer-edge dataset."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSplit:
    dataset: str
    seed: int
    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["train"] = list(self.train)
        payload["val"] = list(self.val)
        payload["test"] = list(self.test)
        return payload


def _episode_ids(payload: dict[str, Any], name: str) -> tuple[int, ...]:
    value = payload.get(name)
    if not isinstance(value, list) or any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        raise ValueError(f"split '{name}' must be a JSON list of integer episode IDs")
    return tuple(value)


def load_split(path: Path, *, expected_dataset: str, expected_total: int = 50) -> DatasetSplit:
    """Load and strictly validate the fixed train/validation/test split."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read split manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("split manifest must contain a JSON object")

    dataset = payload.get("dataset")
    seed = payload.get("seed")
    train = _episode_ids(payload, "train")
    val = _episode_ids(payload, "val")
    test = _episode_ids(payload, "test")

    errors: list[str] = []
    if dataset != expected_dataset:
        errors.append(f"dataset is {dataset!r}, expected {expected_dataset!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        errors.append("seed must be an integer")
    if (len(train), len(val), len(test)) != (40, 5, 5):
        errors.append(f"split sizes must be 40/5/5, got {len(train)}/{len(val)}/{len(test)}")

    named = {"train": train, "val": val, "test": test}
    for name, ids in named.items():
        duplicates = sorted({episode_id for episode_id in ids if ids.count(episode_id) > 1})
        if duplicates:
            errors.append(f"duplicate episode IDs in {name}: {duplicates}")

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(set(named[left]) & set(named[right]))
        if overlap:
            errors.append(f"overlap between {left} and {right}: {overlap}")

    all_ids = set(train) | set(val) | set(test)
    expected_ids = set(range(expected_total))
    out_of_range = sorted(all_ids - expected_ids)
    missing = sorted(expected_ids - all_ids)
    if out_of_range:
        errors.append(f"out-of-range episode IDs: {out_of_range}")
    if missing:
        errors.append(f"missing episode IDs: {missing}")

    if errors:
        raise ValueError("invalid split manifest: " + "; ".join(errors))

    return DatasetSplit(
        dataset=str(dataset),
        seed=int(seed),
        train=train,
        val=val,
        test=test,
    )


def write_cleaned_split(source: DatasetSplit, output_path: Path, cleaned_dataset: str) -> DatasetSplit:
    """Write the same episode IDs under the cleaned dataset identity."""

    if not cleaned_dataset.strip():
        raise ValueError("cleaned dataset name must not be empty")
    cleaned = DatasetSplit(
        dataset=cleaned_dataset,
        seed=source.seed,
        train=source.train,
        val=source.val,
        test=source.test,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(cleaned.to_dict(), indent=2) + "\n", encoding="utf-8")
    return cleaned
