from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from src.drawer_edge_pipeline.trim_dataset import detect_motion_bounds, rebuild_trimmed_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset


class TrimBoundsTests(unittest.TestCase):
    def test_detects_motion_and_keeps_ten_context_frames(self) -> None:
        states = np.zeros((50, 6), dtype=np.float32)
        states[20:35, 0] = 4.0

        bounds = detect_motion_bounds(states)

        self.assertEqual((bounds.onset, bounds.last_motion), (20, 34))
        self.assertEqual((bounds.start, bounds.stop), (10, 45))

    def test_clips_context_at_episode_start(self) -> None:
        states = np.zeros((30, 6), dtype=np.float32)
        states[3:10, 1] = 4.0
        bounds = detect_motion_bounds(states, baseline_frames=3)
        self.assertEqual((bounds.start, bounds.stop), (0, 20))

    def test_clips_context_at_episode_end(self) -> None:
        states = np.zeros((50, 6), dtype=np.float32)
        states[45:, 2] = -4.0
        self.assertEqual((detect_motion_bounds(states).start, detect_motion_bounds(states).stop), (35, 50))

    def test_arm_threshold_is_inclusive(self) -> None:
        states = np.zeros((40, 6), dtype=np.float32)
        states[20:21, 4] = 3.0
        bounds = detect_motion_bounds(states)
        self.assertEqual((bounds.onset, bounds.last_motion), (20, 20))

    def test_gripper_threshold_is_inclusive(self) -> None:
        states = np.zeros((40, 6), dtype=np.float32)
        states[22:25, 5] = 2.0
        bounds = detect_motion_bounds(states)
        self.assertEqual((bounds.onset, bounds.last_motion), (22, 24))

    def test_rejects_episode_shorter_than_baseline(self) -> None:
        with self.assertRaisesRegex(ValueError, "baseline"):
            detect_motion_bounds(np.zeros((14, 6), dtype=np.float32))

    def test_rejects_wrong_state_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            detect_motion_bounds(np.zeros((30, 5), dtype=np.float32))

    def test_rejects_episode_without_motion(self) -> None:
        with self.assertRaisesRegex(ValueError, "no motion"):
            detect_motion_bounds(np.zeros((30, 6), dtype=np.float32))

    def test_ignores_initial_settling_before_first_stable_baseline(self) -> None:
        states = np.zeros((60, 6), dtype=np.float32)
        states[:8, 0] = np.linspace(12.0, 1.5, 8)
        states[30:40, 1] = 4.0

        bounds = detect_motion_bounds(states)

        self.assertEqual(bounds.onset, 30)

    def test_trims_final_idle_even_when_final_gripper_pose_differs(self) -> None:
        states = np.zeros((60, 6), dtype=np.float32)
        states[20:40, 0] = 4.0
        states[40:, 5] = 10.0

        bounds = detect_motion_bounds(states)

        self.assertEqual(bounds.onset, 20)
        self.assertEqual(bounds.last_motion, 39)
        self.assertEqual(bounds.stop, 50)


class DatasetRebuildTests(unittest.TestCase):
    def make_source(self, root: Path) -> None:
        names = [f"joint_{index}" for index in range(6)]
        dataset = LeRobotDataset.create(
            repo_id="source_dataset",
            root=root,
            fps=30,
            robot_type="so101_follower",
            use_videos=False,
            features={
                "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
                "action": {"dtype": "float32", "shape": (6,), "names": names},
            },
        )
        for episode_index in range(50):
            for frame_index in range(25):
                state = np.zeros(6, dtype=np.float32)
                if 15 <= frame_index < 20:
                    state[episode_index % 5] = 4.0
                dataset.add_frame(
                    {
                        "observation.state": state,
                        "action": state + np.float32(0.5),
                        "task": "test drawer edge",
                    }
                )
            dataset.save_episode(parallel_encoding=False)
        dataset.finalize()

    def write_split(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "dataset": "source_dataset",
                    "seed": 20260930,
                    "train": list(range(40)),
                    "val": list(range(40, 45)),
                    "test": list(range(45, 50)),
                }
            ),
            encoding="utf-8",
        )

    def test_rebuild_preserves_alignment_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "source_dataset"
            output_root = root / "clean_dataset"
            source_split = root / "source_split.json"
            clean_split = root / "clean_split.json"
            self.make_source(source_root)
            self.write_split(source_split)
            source_info_before = (source_root / "meta" / "info.json").read_bytes()

            records = rebuild_trimmed_dataset(
                source_root=source_root,
                output_root=output_root,
                source_repo_id="source_dataset",
                output_repo_id="clean_dataset",
                split_path=source_split,
                output_split_path=clean_split,
            )

            clean = LeRobotDataset("clean_dataset", root=output_root)
            self.assertEqual(clean.num_episodes, 50)
            self.assertEqual(len(clean), 1000)
            self.assertEqual([record["new_length"] for record in records], [20] * 50)
            self.assertEqual((records[0]["start"], records[0]["stop"]), (5, 25))
            self.assertEqual(records[0]["trailing_idle_frames"], 5)
            self.assertEqual(clean[0]["task"], "test drawer edge")
            np.testing.assert_allclose(clean[0]["action"].numpy(), clean[0]["observation.state"].numpy() + 0.5)
            self.assertEqual(float(clean[0]["timestamp"]), 0.0)
            self.assertEqual(int(clean[20]["episode_index"]), 1)
            self.assertEqual((source_root / "meta" / "info.json").read_bytes(), source_info_before)
            self.assertEqual(json.loads(clean_split.read_text())["dataset"], "clean_dataset")
            self.assertTrue((output_root / "meta" / "trim_report.csv").is_file())
            self.assertTrue((output_root / "meta" / "trim_report.json").is_file())

    def test_rejects_existing_output_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "source_dataset"
            output_root = root / "already_exists"
            source_split = root / "source_split.json"
            self.make_source(source_root)
            self.write_split(source_split)
            output_root.mkdir()

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                rebuild_trimmed_dataset(
                    source_root=source_root,
                    output_root=output_root,
                    source_repo_id="source_dataset",
                    output_repo_id="clean_dataset",
                    split_path=source_split,
                    output_split_path=root / "clean_split.json",
                )


if __name__ == "__main__":
    unittest.main()
