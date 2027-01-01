from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lerobot.common import train_utils
from scripts.training import lerobot_train_inference_checkpoints as checkpoint_runner


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "training" / "train_drawer_edge50_act.sh"


class TrainingPipelineShellTests(unittest.TestCase):
    def test_50k_preflight_starts_fresh_and_preserves_original_dataset_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts/training" / SCRIPT.name
            script.parent.mkdir(parents=True)
            shutil.copy2(SCRIPT, script)
            result = subprocess.run(
                ["bash", str(script), "--experiment=50k", "--preflight"],
                env={**os.environ, "SO101_TEST_MODE": "1"}, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for expected in ("steps=50000", "eval_steps=2500", "save_freq=5000", "initialization=fresh",
                             "checkpoint_state=latest_full", "minimum_free_disk_gib=4"):
                self.assertIn(expected, result.stdout)
            self.assertNotIn("--policy.path=", result.stdout)
            self.assertFalse((root / "outputs").exists())

    def test_shell_syntax_is_valid(self) -> None:
        completed = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_preflight_prints_complete_fixed_contract_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            isolated_root = Path(tmp)
            isolated_script = isolated_root / "scripts" / "training" / SCRIPT.name
            isolated_script.parent.mkdir(parents=True)
            shutil.copy2(SCRIPT, isolated_script)
            env = {**os.environ, "SO101_TEST_MODE": "1"}
            completed = subprocess.run(
                ["bash", str(isolated_script), "--preflight"],
                cwd=isolated_root,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            output = completed.stdout
            for expected in (
                "so101_drawer_edge_grasp_50ep_v1_20260930_155133",
                "so101_drawer_edge_grasp_50ep_clean_v2_20260930",
                "drawer_edge50_act_clean_chunk100_action100_15k_20260930",
                "steps=15000",
                "batch_size=8",
                "chunk_size=100",
                "n_action_steps=100",
                "log_freq=200",
                "eval_steps=3000",
                "save_freq=3000",
                "CUDA device: TEST NVIDIA GeForce RTX 4090",
                "split=40 train / 5 validation / 5 final test",
                "checkpoints=3000,6000,9000,12000,15000",
            ):
                self.assertIn(expected, output)
            self.assertFalse(
                (
                    isolated_root
                    / "outputs"
                    / "train"
                    / "drawer_edge50_act_clean_chunk100_action100_15k_20260930"
                ).exists()
            )

    def test_script_preserves_lerobot_train_exit_code_through_tee(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", text)
        self.assertIn("PIPESTATUS[0]", text)
        self.assertIn("outputs/train_logs", text)
        self.assertIn("--reuse-clean-dataset", text)

    def test_train_only_stats_are_written_at_dataset_root(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('--output-root "$training_root"', text)
        self.assertNotIn('--output-root "$training_root/meta"', text)

    def test_launcher_uses_dataset_split_val_field(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("split.val", text)
        self.assertNotIn("split.validation", text)

    def test_launcher_uses_inference_only_checkpoint_runner(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        runner = REPO_ROOT / "scripts" / "training" / "lerobot_train_inference_checkpoints.py"
        self.assertTrue(runner.is_file())
        self.assertIn("lerobot_train_inference_checkpoints.py", text)
        runner_text = runner.read_text(encoding="utf-8")
        self.assertIn("train_utils.save_training_state = skip_training_state", runner_text)

    def test_checkpoint_runner_disables_training_state_before_training(self) -> None:
        original = train_utils.save_training_state
        try:
            with patch.object(checkpoint_runner.lerobot_train, "main") as train_main:
                checkpoint_runner.main()
            train_main.assert_called_once_with()
            self.assertIs(train_utils.save_training_state, checkpoint_runner.skip_training_state)
        finally:
            train_utils.save_training_state = original


if __name__ == "__main__":
    unittest.main()
