#!/usr/bin/env python3
"""Keep every model checkpoint and the most recent complete training state."""

from pathlib import Path
import shutil
from typing import Any

from lerobot.common import train_utils
from lerobot.scripts import lerobot_train

original_save_training_state = train_utils.save_training_state


def save_latest_training_state(checkpoint_dir: Path, train_step: int, *args: Any, **kwargs: Any) -> None:
    checkpoint_dir = Path(checkpoint_dir)
    if checkpoint_dir.parent.name != "checkpoints" or checkpoint_dir.name != f"{train_step:06d}":
        raise ValueError(f"unexpected checkpoint directory: {checkpoint_dir}")
    # Never remove the previous recovery point until the new state is saved.
    original_save_training_state(checkpoint_dir, train_step, *args, **kwargs)
    for previous in checkpoint_dir.parent.iterdir():
        if previous.is_symlink() or not previous.is_dir() or not previous.name.isdecimal():
            continue
        if int(previous.name) >= train_step:
            continue
        state = previous / "training_state"
        if state.is_dir() and not state.is_symlink():
            shutil.rmtree(state)
    print(f"Complete resume state retained at {checkpoint_dir / 'training_state'}", flush=True)


def main() -> None:
    train_utils.save_training_state = save_latest_training_state
    lerobot_train.main()


if __name__ == "__main__":
    main()
