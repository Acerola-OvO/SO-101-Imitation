from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from src.drawer_edge_pipeline.evaluate_checkpoint import (
    EXPECTED_TEST_EPISODES,
    MetricAccumulator,
    append_test_results,
    evaluate_checkpoint,
    json_compatible,
)

TRAIN_IDS = [
    16, 22, 28, 9, 4, 6, 45, 20, 48, 38, 18, 30, 15, 13, 42, 8, 0, 7, 33, 23,
    24, 10, 21, 12, 35, 11, 37, 44, 5, 41, 34, 31, 2, 39, 27, 49, 17, 36, 3, 1,
]
VAL_IDS = [26, 32, 47, 19, 43]


class OfflineMetricTests(unittest.TestCase):
    def test_accumulator_weights_unequal_batches_by_sample_count(self) -> None:
        metrics = MetricAccumulator()
        metrics.update(batch_size=8, total_loss=0.2, l1_loss=0.1, kld_loss=0.01)
        metrics.update(batch_size=2, total_loss=0.7, l1_loss=0.6, kld_loss=0.06)

        mean = metrics.mean()

        self.assertEqual(mean["samples"], 10)
        self.assertAlmostEqual(mean["total_loss"], 0.3)
        self.assertAlmostEqual(mean["l1_loss"], 0.2)
        self.assertAlmostEqual(mean["kld_loss"], 0.02)

    def make_request_tree(self, root: Path, *, selected_step: int = 9000) -> tuple[Path, Path, Path]:
        run_dir = root / "outputs" / "train" / "run"
        checkpoint = run_dir / "checkpoints" / "009000" / "pretrained_model"
        checkpoint.mkdir(parents=True)
        reports = run_dir / "reports"
        reports.mkdir()
        selected = run_dir / "checkpoints" / f"{selected_step:06d}" / "pretrained_model"
        (reports / "checkpoint_ranking.json").write_text(
            json.dumps({"selected_step": selected_step, "selected_checkpoint": str(selected)}),
            encoding="utf-8",
        )
        dataset_root = root / "clean_dataset"
        dataset_root.mkdir()
        split_path = root / "split.json"
        split_path.write_text(
            json.dumps(
                {
                    "dataset": "clean_dataset",
                    "seed": 20260930,
                    "train": TRAIN_IDS,
                    "val": VAL_IDS,
                    "test": list(EXPECTED_TEST_EPISODES),
                }
            ),
            encoding="utf-8",
        )
        return checkpoint, dataset_root, split_path

    def test_rejects_test_ids_other_than_fixed_final_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, dataset_root, split_path = self.make_request_tree(Path(tmp))
            payload = json.loads(split_path.read_text())
            payload["train"] = [14 if episode_id == 39 else episode_id for episode_id in TRAIN_IDS]
            payload["test"] = [39, 46, 40, 25, 29]
            split_path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "fixed final-test"):
                evaluate_checkpoint(checkpoint, dataset_root, split_path, device="cpu")

    def test_rejects_checkpoint_that_is_not_recorded_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, dataset_root, split_path = self.make_request_tree(Path(tmp), selected_step=6000)

            with self.assertRaisesRegex(ValueError, "validation-selected winner"):
                evaluate_checkpoint(checkpoint, dataset_root, split_path, device="cpu")


class OfflineOutputTests(unittest.TestCase):
    def test_json_compatible_converts_nested_policy_features(self) -> None:
        class FeatureType(Enum):
            VISUAL = "VISUAL"

        @dataclass
        class PolicyFeature:
            type: FeatureType
            shape: tuple[int, ...]

        payload = {
            "input_features": {
                "observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 480, 640))
            }
        }

        converted = json_compatible(payload)

        self.assertEqual(
            converted,
            {
                "input_features": {
                    "observation.images.top": {
                        "type": "VISUAL",
                        "shape": [3, 480, 640],
                    }
                }
            },
        )
        json.dumps(converted)

    def result(self) -> dict[str, object]:
        episodes = [
            {
                "episode_id": episode_id,
                "samples": 10,
                "total_loss": 0.20 + index * 0.01,
                "l1_loss": 0.10 + index * 0.01,
                "kld_loss": 0.01,
            }
            for index, episode_id in enumerate(EXPECTED_TEST_EPISODES)
        ]
        return {
            "checkpoint": "/tmp/run/checkpoints/009000/pretrained_model",
            "device": "cuda",
            "batch_size": 8,
            "test_episode_ids": list(EXPECTED_TEST_EPISODES),
            "overall": {
                "samples": 50,
                "total_loss": 0.22,
                "l1_loss": 0.12,
                "kld_loss": 0.01,
            },
            "episodes": episodes,
        }

    def test_appends_json_csv_markdown_and_terminal_summary_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            reports = run_dir / "reports"
            reports.mkdir(parents=True)
            (reports / "report.md").write_text("# Training report\n", encoding="utf-8")
            terminal = io.StringIO()

            with redirect_stdout(terminal):
                append_test_results(run_dir, self.result())

            with (reports / "final_test_metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            saved = json.loads((reports / "final_test_metrics.json").read_text())
            markdown = (reports / "report.md").read_text()

            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["scope"], "overall")
            self.assertEqual(saved["test_episode_ids"], list(EXPECTED_TEST_EPISODES))
            self.assertEqual(markdown.count("## Final offline test"), 1)
            self.assertIn("Final offline test", terminal.getvalue())
            self.assertIn("0.2200", terminal.getvalue())

            with self.assertRaisesRegex(FileExistsError, "already"):
                append_test_results(run_dir, self.result())


if __name__ == "__main__":
    unittest.main()
