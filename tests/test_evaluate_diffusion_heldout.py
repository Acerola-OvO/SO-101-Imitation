"""Frozen DP test-set evaluation gates; no model, network, or robot required."""

import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def validation_fixture(*, current_identity=False):
    report = json.loads((ROOT / "results/dp_validation.json").read_text())
    if current_identity:
        # Synthetic new-run protocol for gate tests; no historical file is changed.
        from src.drawer_edge_pipeline.artifacts import evaluation_identity
        report['protocol']['evaluation_identity'] = evaluation_identity('dp')
    return report


def write_raw_fixture(root):
    path = root / "predictions.npz"
    valid = np.array([[True] * 8] * 3 + [
        [True] * 7 + [False], [True] * 6 + [False] * 2,
        [True] * 5 + [False] * 3, [True] * 4 + [False] * 4,
        [True] * 3 + [False] * 5, [True] * 2 + [False] * 6,
        [True] + [False] * 7,
    ])
    payload = {"frame_index": np.arange(10), "predicted": np.zeros((10, 8, 6)),
               "target": np.zeros((10, 8, 6)), "valid": valid,
               "demonstration_opening": np.zeros((10, 8), dtype=bool)}
    np.savez_compressed(path, **payload)
    row = {"frames": 10, "valid_action_pairs": 52, "raw_predictions": str(path)}
    return path, row, payload


class DiffusionHeldoutTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / "src/drawer_edge_pipeline/evaluate_diffusion_heldout.py").is_file(),
                        "Frozen DP held-out evaluator is not implemented")
        self.ev = importlib.import_module("src.drawer_edge_pipeline.evaluate_diffusion_heldout")

    def test_selection_uses_complete_validation_mean_not_last_checkpoint(self):
        report = validation_fixture()
        winner = self.ev.choose_validation_winner(report)
        self.assertEqual(winner["step"], 50000)
        self.assertEqual(winner["model_sha256"],
                         "5b8ab4c4b8ddb6de408a33fac9370d7105e8a63d1a9e0d0261f4a5beccde19fe")
        self.assertAlmostEqual(winner["validation_normalized_mae"], 0.0326505542280838)
        for cp in report["results"][:2]:
            for run in cp["seeds"]:
                run["overall"]["normalized_mae"] = 0.01
        self.assertEqual(self.ev.choose_validation_winner(report)["step"], 30000)

    def test_smoke_missing_seeds_or_candidates_cannot_select_a_test_model(self):
        for mutation in ["complete", "smoke", "seeds", "candidates", "test_ids", "duplicate"]:
            report = validation_fixture()
            if mutation == "complete":
                report["complete"] = False
            elif mutation == "smoke":
                report["protocol"]["max_batches_per_episode"] = 1
            elif mutation == "seeds":
                report["results"][0]["seeds"].pop()
            elif mutation == "candidates":
                report["results"].pop()
            elif mutation == "test_ids":
                report["protocol"]["validation_ids"] = [14, 46, 40, 25, 29]
            else:
                report["results"][0]["seeds"][1]["seed"] = 20260930
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.ev.choose_validation_winner(report)

    def test_incomplete_episode_or_action_coverage_and_nonfinite_score_are_rejected(self):
        for field in ["frames", "valid_action_pairs", "episode_frames", "nonfinite"]:
            report = validation_fixture()
            run = report["results"][0]["seeds"][0]
            if field == "episode_frames":
                run["episodes"][0]["frames"] -= 1
            elif field == "nonfinite":
                run["overall"]["normalized_mae"] = float("nan")
            else:
                run["overall"][field] -= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.ev.choose_validation_winner(report)

    def test_test_contract_freezes_data_normalization_sampling_and_runtime(self):
        report = validation_fixture(current_identity=True)
        protocol = copy.deepcopy(report["protocol"])
        digest = "5b8ab4c4b8ddb6de408a33fac9370d7105e8a63d1a9e0d0261f4a5beccde19fe"
        self.ev.validate_test_contract(report, protocol, digest)
        for key in ["split_sha256", "training_normalizer_sha256", "policy_config",
                    "action_names", "action_ranges", "packages", "batch_size", "seeds",
                    "opening_threshold_action_units", "stride", "device", "dataset_root"]:
            altered = {**protocol, key: "changed"}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.ev.validate_test_contract(report, altered, digest)

    def test_test_contract_rejects_replaced_weights(self):
        report = validation_fixture(current_identity=True)
        with self.assertRaisesRegex(ValueError, "weight"):
            self.ev.validate_test_contract(report, report["protocol"], "0" * 64)

    def test_raw_coverage_accepts_all_frames_and_only_real_future_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path, row, _ = write_raw_fixture(Path(temp))
            verified = self.ev.verify_episode_coverage(row, 10)
            self.assertEqual(verified["frames"], 10)
            self.assertEqual(verified["valid_action_pairs"], 52)
            self.assertEqual(verified["sha256"], self.ev.file_hash(path))

    def test_raw_coverage_rejects_duplicates_padding_errors_and_nonfinite_actions(self):
        for mutation in ["frames", "mask", "nonfinite", "opening"]:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                path, row, payload = write_raw_fixture(Path(temp))
                if mutation == "frames":
                    payload["frame_index"][5] = 4
                elif mutation == "mask":
                    payload["valid"][-1, -1] = True
                elif mutation == "nonfinite":
                    payload["predicted"][-1, -1, 0] = float("nan")
                else:
                    payload["demonstration_opening"][-1, -1] = True
                np.savez_compressed(path, **payload)
                with self.assertRaises(ValueError):
                    self.ev.verify_episode_coverage(row, 10)

    def test_dataset_fingerprint_detects_changed_video_and_ignores_unrelated_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "meta").mkdir()
            (root / "videos").mkdir()
            (root / "meta/info.json").write_text("{}")
            (root / "videos/camera.mp4").write_bytes(b"original")
            before = self.ev.dataset_fingerprint(root)
            (root / "notes.txt").write_text("not evaluation input")
            self.assertEqual(before, self.ev.dataset_fingerprint(root))
            (root / "videos/camera.mp4").write_bytes(b"changed")
            self.assertNotEqual(before, self.ev.dataset_fingerprint(root))

    def test_test_report_preserves_scope_and_never_overwrites_existing_results(self):
        result = {"complete": True, "protocol": {"scope": "test"},
                  "selection": {"step": 50000}, "results": validation_fixture()["results"][2:]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.ev.write_report(root, result)
            saved = (root / "metrics.json").read_bytes()
            self.assertEqual(json.loads(saved)["protocol"]["scope"], "test")
            with self.assertRaises(FileExistsError):
                self.ev.write_report(root, result)
            self.assertEqual(saved, (root / "metrics.json").read_bytes())

    def test_no_opening_pairs_are_reported_as_unavailable_not_zero_or_an_exception(self):
        cp = validation_fixture()["results"][2]
        for run in cp["seeds"]:
            run["overall"].update({"opening_action_pairs": 0, "opening_gripper_mae": None,
                                   "opening_gripper_signed_error": None})
        result = {"complete": True, "protocol": {"scope": "test"},
                  "selection": {"step": 50000}, "results": [cp]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            try:
                self.ev.write_report(root, result)
            except TypeError as exc:
                self.fail(f"Unavailable opening metrics must still produce a report: {exc}")
            saved = json.loads((root / "metrics.json").read_text())
            self.assertIsNone(saved["results"][0]["seeds"][0]["overall"]["opening_gripper_mae"])
            self.assertIn("| opening_gripper_mae | N/A", (root / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
