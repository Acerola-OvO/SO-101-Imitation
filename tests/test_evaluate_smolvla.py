"""SmolVLA offline-evaluation boundaries, without network or robot hardware."""

import copy
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


def validation_fixture(*, current_identity=False):
    report = {
        "complete": True,
        "protocol": {
            "scope": "validation", "episode_ids": [26, 32, 47, 19, 43],
            "seeds": [20260930, 20260931, 20260932], "batch_size": 8,
            "opening_threshold": 1.0, "dataset_sha256": {"data.parquet": "abc"},
            "split_sha256": "split", "normalizer_sha256": "stats",
            "model_revision": "revision", "action_windows": [1, 8, 50],
            "stride": 1, "max_batches_per_episode": 0,
            "evaluator_sha256": "evaluator", "metric_helper_sha256": "helper",
            "model_manifest_sha256": "manifest", "policy_config": {"chunk_size": 50},
            "action_names": ["gripper.pos"], "action_ranges": [100.],
            "packages": {"lerobot": "0.6.1"}, "vlm_assets_sha256": {"config": "config_hash"},
        },
        "results": [
            {"step": step, "model_sha256": str(step), "seeds": [
                {"seed": seed, "overall": {"frames": 1674, "valid_action_pairs": 77575,
                                           "normalized_mae": value},
                 "episodes": [{"episode_id": ep, "frames": frames,
                               "valid_action_pairs": pairs} for ep, frames, pairs in [
                                   (26, 375, 17525), (32, 319, 14725), (47, 314, 14475),
                                   (19, 312, 14375), (43, 354, 16475)]]}
                for seed in [20260930, 20260931, 20260932]]}
            for step, value in [(5000, .3), (10000, .2), (15000, .2), (20000, .4)]
        ],
    }
    if current_identity:
        # Synthetic new-run protocol for gate tests; no historical file is changed.
        from src.drawer_edge_pipeline.artifacts import evaluation_identity
        report['protocol']['evaluation_identity'] = evaluation_identity('smolvla')
    return report


class SmolVLAEvaluationTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "src/drawer_edge_pipeline/evaluate_smolvla.py"
        self.assertTrue(path.is_file(), "SmolVLA evaluator is not implemented")
        self.ev = importlib.import_module("src.drawer_edge_pipeline.evaluate_smolvla")

    def test_targets_start_at_current_action_and_exclude_padded_future(self):
        action = torch.zeros(1, 4, 6)
        action[0, :, 5] = torch.tensor([2., 4., 1., 8.])
        pad = torch.tensor([[False, False, False, True]])
        target, valid, opening = self.ev.aligned_targets(action, pad, 5, 1.)
        self.assertEqual(target[0, :, 5].tolist(), [2., 4., 1., 8.])
        self.assertEqual(valid.tolist(), [[True, True, True, False]])
        self.assertEqual(opening.tolist(), [[False, True, False, False]])

    def test_opening_never_uses_a_padded_predecessor(self):
        action = torch.arange(4.).reshape(1, 4, 1).repeat(1, 1, 6)
        _, _, opening = self.ev.aligned_targets(
            action, torch.tensor([[True, False, False, False]]), 5, .5)
        self.assertEqual(opening.tolist(), [[False, False, True, True]])

    def test_sampler_receives_language_but_never_demonstration_actions(self):
        processed = {"observation.state": torch.zeros(2, 6),
                     "observation.language.tokens": torch.ones(2, 48),
                     "observation.language.attention_mask": torch.ones(2, 48),
                     "action": torch.zeros(2, 50, 6), "action_is_pad": torch.zeros(2, 50),
                     "episode_index": torch.zeros(2), "task": ["task", "task"]}
        self.assertEqual(set(self.ev.observations_only(processed)), {
            "observation.state", "observation.language.tokens", "observation.language.attention_mask"})

    def test_selection_uses_full_validation_seed_mean_and_earlier_step_tie(self):
        report = validation_fixture()
        self.assertEqual(self.ev.choose_validation_winner(report)["step"], 10000)
        report["results"][1]["seeds"][0]["overall"]["normalized_mae"] = .5
        self.assertEqual(self.ev.choose_validation_winner(report)["step"], 15000)

    def test_smoke_partial_coverage_and_missing_candidates_cannot_select_test_model(self):
        for mutation in ["incomplete", "frames", "steps", "seeds", "nonfinite", "test_ids"]:
            report = validation_fixture()
            if mutation == "incomplete":
                report["complete"] = False
            elif mutation == "frames":
                report["results"][0]["seeds"][0]["overall"]["frames"] = 1673
            elif mutation == "steps":
                report["results"].pop()
            elif mutation == "seeds":
                report["results"][0]["seeds"].pop()
            elif mutation == "nonfinite":
                report["results"][0]["seeds"][0]["overall"]["normalized_mae"] = float("nan")
            else:
                report["protocol"]["episode_ids"] = [14, 46, 40, 25, 29]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.ev.choose_validation_winner(report)

    def test_test_contract_rejects_changed_data_stats_seeds_or_batching(self):
        report = validation_fixture(current_identity=True)
        protocol = copy.deepcopy(report["protocol"])
        self.ev.validate_test_contract(report, protocol)
        for key, value in [("batch_size", 4), ("seeds", [1]),
                           ("dataset_sha256", {"data.parquet": "changed"}),
                           ("split_sha256", "changed"), ("normalizer_sha256", "changed"),
                           ("model_revision", "changed"), ("opening_threshold", 2.)]:
            altered = {**protocol, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.ev.validate_test_contract(report, altered)

    def test_selection_rejects_partial_horizon_and_falsely_marked_complete_smoke(self):
        for key, value in [("action_windows", [1]), ("stride", 2), ("max_batches_per_episode", 1)]:
            report = validation_fixture()
            report["protocol"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.ev.choose_validation_winner(report)
        report = validation_fixture()
        report["results"][0]["seeds"][0]["overall"]["valid_action_pairs"] = 1
        with self.assertRaises(ValueError):
            self.ev.choose_validation_winner(report)
        report = validation_fixture()
        report["results"][0]["seeds"][0]["episodes"][0]["frames"] = 374
        with self.assertRaises(ValueError):
            self.ev.choose_validation_winner(report)

    def test_test_contract_freezes_evaluator_processors_policy_schema_and_runtime(self):
        report = validation_fixture(current_identity=True)
        for key in ["evaluator_sha256", "metric_helper_sha256", "model_manifest_sha256",
                    "policy_config", "action_names", "action_ranges", "packages", "vlm_assets_sha256"]:
            altered = {**report["protocol"], key: "changed"}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.ev.validate_test_contract(report, altered)

    def test_observation_cache_decodes_once_and_collation_does_not_mutate_cached_samples(self):
        class Samples(torch.utils.data.Dataset):
            def __init__(self):
                self.reads = 0

            def __len__(self):
                return 2

            def __getitem__(self, index):
                self.reads += 1
                return {"image": torch.full((3, 2, 2), index, dtype=torch.uint8), "task": "task"}

        source = Samples()
        self.assertTrue(callable(getattr(self.ev, "cache_observations", None)), "Observation cache not implemented")
        cached = self.ev.cache_observations(source)
        for _ in range(2):
            batch = next(iter(torch.utils.data.DataLoader(cached, batch_size=2)))
            batch["image"].fill_(99)
        self.assertEqual(source.reads, 2)
        self.assertEqual(cached[1]["image"].sum().item(), 12)

    def test_new_report_does_not_overwrite_existing_result(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.json"
            self.ev.write_json_new(path, {"complete": False})
            with self.assertRaises(FileExistsError):
                self.ev.write_json_new(path, {"complete": True})
            self.assertEqual(json.loads(path.read_text()), {"complete": False})

    def test_real_batch_loop_masks_padding_preserves_targets_and_counts_partial_batch(self):
        class SmallPolicy(torch.nn.Module):
            def reset(self):
                pass

            def forward(self, batch):
                valid = ~batch["action_is_pad"]
                # The real evaluator must weight this valid-pair mean, not batch size.
                loss = batch["action"][valid].abs().mean()
                return loss, {}

            def predict_action_chunk(self, batch):
                if "action" in batch or "observation.language.tokens" not in batch:
                    raise ValueError("Sampler input leaks labels or loses task tokens")
                return torch.zeros(len(batch["observation.state"]), 3, 6)

        dataset = []
        for i, value in enumerate([1., 2., 3.]):
            action = torch.full((3, 6), value)
            pad = torch.arange(3) >= 3 - i
            action[pad] = 999.
            dataset.append({"action": action, "action_is_pad": pad,
                            "episode_index": 26, "frame_index": i,
                            "observation.state": torch.zeros(6), "task": self.ev.TASK})

        def pre(batch):
            batch["observation.language.tokens"] = torch.ones(len(batch["task"]), 48)
            return batch

        with tempfile.TemporaryDirectory() as temp:
            row = self.ev.evaluate_episode(
                SmallPolicy(), pre, lambda x: x, dataset, SimpleNamespace(chunk_size=3),
                seed=1, episode=26, batch_size=2, max_batches=0, threshold=1.,
                names=["a", "b", "c", "d", "e", "gripper.pos"], ranges=np.full(6, 10.),
                gripper=5, device="cpu", raw_dir=Path(temp))
            self.assertEqual(row["frames"], 3)
            self.assertEqual(row["valid_action_pairs"], 6)
            self.assertAlmostEqual(row["normalized_mae"], 1.6666666666666667 / 10)
            self.assertAlmostEqual(row["flow_matching_loss"], 1.6666666666666667, places=6)
            raw = np.load(row["raw_predictions"])
            self.assertEqual(raw["frame_index"].tolist(), [0, 1, 2])
            self.assertEqual(raw["valid"].sum(), 6)
            self.assertEqual(raw["target"][2, 2, 0], 999.)


if __name__ == "__main__":
    unittest.main()
