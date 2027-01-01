from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.drawer_edge_pipeline.splits import load_split, write_cleaned_split


SOURCE_DATASET = "so101_drawer_edge_grasp_50ep_v1_20260930_155133"
CLEAN_DATASET = "so101_drawer_edge_grasp_50ep_clean_v2_20260930"


def valid_payload() -> dict[str, object]:
    return {
        "dataset": SOURCE_DATASET,
        "seed": 20260930,
        "train": list(range(40)),
        "val": list(range(40, 45)),
        "test": list(range(45, 50)),
    }


class DatasetSplitTests(unittest.TestCase):
    def write_payload(self, root: Path, payload: dict[str, object]) -> Path:
        path = root / "split.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_loads_exact_40_5_5_split_as_immutable_tuples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            split = load_split(
                self.write_payload(Path(tmp), valid_payload()),
                expected_dataset=SOURCE_DATASET,
            )

        self.assertEqual(len(split.train), 40)
        self.assertEqual(len(split.val), 5)
        self.assertEqual(len(split.test), 5)
        self.assertIsInstance(split.train, tuple)
        self.assertEqual(split.seed, 20260930)

    def test_cleaned_manifest_changes_only_dataset_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = load_split(
                self.write_payload(root, valid_payload()),
                expected_dataset=SOURCE_DATASET,
            )
            output = root / "clean_split.json"

            cleaned = write_cleaned_split(source, output, CLEAN_DATASET)
            output_text = output.read_text(encoding="utf-8")
            payload = json.loads(output_text)

        self.assertEqual(cleaned.dataset, CLEAN_DATASET)
        self.assertEqual(cleaned.seed, source.seed)
        self.assertEqual(cleaned.train, source.train)
        self.assertEqual(cleaned.val, source.val)
        self.assertEqual(cleaned.test, source.test)
        self.assertEqual(payload["dataset"], CLEAN_DATASET)
        self.assertTrue(output_text.endswith("\n"))

    def assert_invalid(self, payload: dict[str, object], message: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_payload(Path(tmp), payload)
            with self.assertRaisesRegex(ValueError, message):
                load_split(path, expected_dataset=SOURCE_DATASET)

    def test_rejects_duplicate_ids(self) -> None:
        payload = valid_payload()
        payload["train"] = [0, *range(39)]
        self.assert_invalid(payload, "duplicate")

    def test_rejects_overlap_between_splits(self) -> None:
        payload = valid_payload()
        payload["val"] = [39, 41, 42, 43, 44]
        self.assert_invalid(payload, "overlap")

    def test_rejects_missing_ids(self) -> None:
        payload = valid_payload()
        payload["train"] = list(range(1, 40))
        self.assert_invalid(payload, "missing")

    def test_rejects_out_of_range_ids(self) -> None:
        payload = valid_payload()
        payload["test"] = [45, 46, 47, 48, 50]
        self.assert_invalid(payload, "out-of-range")

    def test_rejects_wrong_split_sizes(self) -> None:
        payload = valid_payload()
        payload["train"] = list(range(39))
        payload["val"] = list(range(39, 45))
        self.assert_invalid(payload, "40/5/5")

    def test_rejects_wrong_source_dataset(self) -> None:
        payload = valid_payload()
        payload["dataset"] = "wrong_dataset"
        self.assert_invalid(payload, "dataset")


if __name__ == "__main__":
    unittest.main()
