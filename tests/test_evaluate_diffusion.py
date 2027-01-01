"""DP evaluation contracts: no robot, no weights, no final-test leakage."""

import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class DiffusionEvaluationTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "src/drawer_edge_pipeline/evaluate_diffusion.py"
        self.assertTrue(path.is_file(), "DP evaluator is not implemented")
        self.ev = importlib.import_module("src.drawer_edge_pipeline.evaluate_diffusion")

    def test_alignment_excludes_past_and_padded_future(self):
        action = torch.arange(16.0).reshape(1, 16, 1).repeat(1, 1, 6)
        pad = torch.zeros(1, 16, dtype=torch.bool)
        pad[:, 7:] = True
        target, valid, opening = self.ev.aligned_targets(action, pad, 2, 8, 5, 0.5)
        self.assertEqual(target[0, :, 0].tolist(), [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(valid.tolist(), [[True] * 6 + [False] * 2])
        self.assertEqual(opening.tolist(), [[True] * 6 + [False] * 2])

    def test_opening_does_not_use_padded_past_or_closing_motion(self):
        action = torch.zeros(1, 4, 6)
        action[0, :, 5] = torch.tensor([0., 3., 1., 5.])
        pad = torch.tensor([[True, False, False, False]])
        _, _, opening = self.ev.aligned_targets(action, pad, 2, 3, 5, 1.)
        self.assertEqual(opening.tolist(), [[False, False, True]])

    def test_masked_metrics_weight_action_pairs_not_batches(self):
        m = self.ev.ActionMetrics(["joint", "gripper.pos"], [10., 100.], 1)
        pred = np.array([[[1., 10.], [100., 100.]]])
        target = np.zeros_like(pred)
        m.update(pred, target, np.array([[True, False]]), np.array([[True, False]]))
        m.update(np.array([[[3., 30.], [5., 50.]]]), np.zeros((1, 2, 2)),
                 np.array([[True, True]]), np.array([[False, False]]))
        result = m.summary()
        self.assertEqual(result["valid_action_pairs"], 3)
        self.assertAlmostEqual(result["normalized_mae"], 0.3)
        self.assertEqual(result["per_joint_mae"], {"joint": 3., "gripper.pos": 30.})
        self.assertEqual(result["opening_action_pairs"], 1)
        self.assertEqual(result["opening_gripper_signed_error"], 10.)

    def test_no_opening_returns_null_not_a_fake_zero(self):
        m = self.ev.ActionMetrics(["gripper.pos"], [100.], 0)
        m.update(np.zeros((1, 1, 1)), np.zeros((1, 1, 1)),
                 np.ones((1, 1), dtype=bool), np.zeros((1, 1), dtype=bool))
        self.assertIsNone(m.summary()["opening_gripper_mae"])

    def test_nonfinite_predictions_are_rejected_even_if_padded(self):
        m = self.ev.ActionMetrics(["gripper.pos"], [100.], 0)
        with self.assertRaisesRegex(ValueError, "finite"):
            m.update(np.array([[[float("nan")]]]), np.zeros((1, 1, 1)),
                     np.zeros((1, 1), dtype=bool), np.zeros((1, 1), dtype=bool))

    def test_rejects_final_test_and_altered_validation_partition(self):
        split = json.loads((Path(__file__).resolve().parents[1] /
                            "configs/splits/drawer_edge50_split_20260930.json").read_text())
        self.assertEqual(self.ev.validation_ids(split), [26, 32, 47, 19, 43])
        split["val"][0], split["test"][0] = split["test"][0], split["val"][0]
        with self.assertRaisesRegex(ValueError, "fixed"):
            self.ev.validation_ids(split)

    def test_seed_is_independent_of_checkpoint_and_stable_for_same_batch(self):
        a = self.ev.batch_seed(20260930, 26, 0, "sample")
        self.assertEqual(a, self.ev.batch_seed(20260930, 26, 0, "sample"))
        self.assertNotEqual(a, self.ev.batch_seed(20260930, 26, 1, "sample"))
        self.assertNotEqual(a, self.ev.batch_seed(20260930, 26, 0, "loss"))

    def test_metadata_preserves_named_six_dimensional_actions(self):
        names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                 "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
        metadata = SimpleNamespace(fps=30, features={"action": {
            "dtype": "float32", "shape": [6], "names": names,
        }})
        self.assertEqual(self.ev.action_names(metadata), names)
        metadata.features["action"]["names"] = names[:-1] + ["unknown"]
        with self.assertRaisesRegex(ValueError, "gripper"):
            self.ev.action_names(metadata)

    def test_report_never_overwrites_existing_result(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "report"
            result = {"complete": False, "protocol": {}, "results": []}
            self.ev.write_report(root, result)
            before = (root / "metrics.json").read_bytes()
            with self.assertRaises(FileExistsError):
                self.ev.write_report(root, result)
            self.assertEqual((root / "metrics.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
