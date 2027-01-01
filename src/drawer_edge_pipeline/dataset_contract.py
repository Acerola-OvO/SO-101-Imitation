"""Existing drawer-edge evaluation data and saved train-only normalization contract."""

import json
import numpy as np

from .artifacts import file_hash

VAL_IDS = [26, 32, 47, 19, 43]
TEST_IDS = [14, 46, 40, 25, 29]


def validation_ids(payload: dict) -> list[int]:
    if payload.get("val") != VAL_IDS or payload.get("test") != TEST_IDS:
        raise ValueError("Evaluation requires the fixed validation/test partition")
    return list(VAL_IDS)


def action_names(metadata):
    feature = metadata.features["action"]
    if metadata.fps != 30 or tuple(feature["shape"]) != (6,):
        raise ValueError("Expected the fixed 30 FPS 6D dataset")
    names = feature["names"]
    if not isinstance(names, list) or len(names) != 6 or "gripper.pos" not in names:
        raise ValueError("Expected six named action dimensions including gripper.pos")
    return list(names)


def saved_action_ranges(checkpoint):
    from safetensors.torch import load_file
    pipeline = json.loads((checkpoint / "policy_preprocessor.json").read_text())
    normalizers = [step for step in pipeline["steps"] if step["registry_name"] == "normalizer_processor"]
    if len(normalizers) != 1:
        raise ValueError("Expected one saved normalizer")
    stats_path = checkpoint / normalizers[0]["state_file"]
    stats = load_file(str(stats_path))
    if stats["action.count"].item() != 13090:
        raise ValueError("Checkpoint must use the 13090-frame training-only normalization")
    ranges = (stats["action.max"] - stats["action.min"]).numpy().reshape(-1)
    if len(ranges) != 6 or not np.all(ranges > 0):
        raise ValueError("Invalid saved action ranges")
    return ranges, file_hash(stats_path)
