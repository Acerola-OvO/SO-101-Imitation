#!/usr/bin/env python3
"""Run LeRobot training while saving inference-only checkpoints.

The drawer experiment never resumes from intermediate checkpoints. Omitting the
optimizer/RNG training state keeps all five policy candidates while reducing
each checkpoint from roughly 591 MiB to 197 MiB on the current ACT setup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot.common import train_utils
from lerobot.scripts import lerobot_train


def skip_training_state(checkpoint_dir: Path, *args: Any, **kwargs: Any) -> None:
    print(f"Inference-only checkpoint: skipped training state under {checkpoint_dir}")


def main() -> None:
    train_utils.save_training_state = skip_training_state
    lerobot_train.main()


if __name__ == "__main__":
    main()
