import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lerobot.common import train_utils
import torch


class LatestTrainingStateTests(unittest.TestCase):
    def test_optimizer_moments_are_restored_from_latest_state(self):
        from scripts.training import lerobot_train_latest_state as runner
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-5)
        parameter.square().sum().backward()
        optimizer.step()
        expected = optimizer.state[parameter]['exp_avg'].clone()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoints/005000"
            runner.save_latest_training_state(checkpoint, 5000, optimizer)
            restored = torch.optim.AdamW([parameter], lr=1e-5)
            step, restored, _ = train_utils.load_training_state(checkpoint, restored, None)
            self.assertEqual(step, 5000)
            torch.testing.assert_close(restored.state[parameter]['exp_avg'], expected)

    def test_new_state_loads_and_old_model_survives_cleanup(self):
        from scripts.training import lerobot_train_latest_state as runner

        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = Path(tmp) / "checkpoints"
            old, new = checkpoints / "005000", checkpoints / "010000"
            (old / "pretrained_model").mkdir(parents=True)
            (old / "pretrained_model/model.safetensors").write_bytes(b"old-model")
            train_utils.save_training_state(old, 5000)
            runner.save_latest_training_state(new, 10000)
            self.assertTrue((old / "pretrained_model/model.safetensors").is_file())
            self.assertFalse((old / "training_state").exists())
            self.assertEqual(train_utils.load_training_state(new, None, None, load_optimizer=False)[0], 10000)

    def test_failed_save_keeps_previous_resumable_state(self):
        from scripts.training import lerobot_train_latest_state as runner

        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "checkpoints/005000"
            train_utils.save_training_state(old, 5000)
            with patch.object(runner, "original_save_training_state", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    runner.save_latest_training_state(old.parent / "010000", 10000)
            self.assertTrue((old / "training_state/training_step.json").is_file())

    def test_cleanup_ignores_symlinked_checkpoint(self):
        from scripts.training import lerobot_train_latest_state as runner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = root / "external"
            train_utils.save_training_state(external, 1000)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / "001000").symlink_to(external, target_is_directory=True)
            runner.save_latest_training_state(checkpoints / "005000", 5000)
            self.assertTrue((external / "training_state/training_step.json").is_file())
