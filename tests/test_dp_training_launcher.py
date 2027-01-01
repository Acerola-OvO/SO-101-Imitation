"""Exercise the DP launcher without running GPU training."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/training/train_drawer_edge50_dp.py"
CLEAN_NAME = "so101_drawer_edge_grasp_50ep_clean_v2_20260930"


class DPTrainingLauncherTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(LAUNCHER.is_file(), "DP launcher has not been implemented")
        spec = importlib.util.spec_from_file_location("dp_launcher", LAUNCHER)
        self.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launcher)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clean = self.root / "outputs/datasets" / CLEAN_NAME
        meta = self.clean / "meta"
        meta.mkdir(parents=True)
        # Unit tests must run on a clean checkout without private recordings.
        fixed_split = json.loads((ROOT / "configs/splits/drawer_edge50_split_20260930.json").read_text())
        (meta / "split.json").write_text(json.dumps({**fixed_split, "dataset": CLEAN_NAME}))
        (meta / "info.json").write_text(json.dumps({
            "total_episodes": 50, "fps": 30,
            "features": {
                "action": {"shape": [6]}, "observation.state": {"shape": [6]},
                "observation.images.wrist": {"shape": [480, 640, 3]},
                "observation.images.top": {"shape": [480, 640, 3]},
            },
        }))
        source_split = self.root / "configs/splits/drawer_edge50_split_20260930.json"
        source_split.parent.mkdir(parents=True)
        shutil.copy2(ROOT / "configs/splits" / source_split.name, source_split)
        episode_dir = meta / "episodes/chunk-000"
        episode_dir.mkdir(parents=True)
        rows = []
        for i in range(50):
            # Non-training episodes have extreme stats: leakage would be visible.
            mean = 1.0 if i in fixed_split["train"] else 1000.0
            rows.append({
                "episode_index": i, "length": 20, "tasks": ["grasp drawer edge"],
                "stats/action/count": [20], "stats/action/min": [mean - 1] * 6,
                "stats/action/max": [mean + 1] * 6, "stats/action/mean": [mean] * 6,
                "stats/action/std": [0.5] * 6,
            })
        pq.write_table(pa.Table.from_pylist(rows), episode_dir / "file-000.parquet")
        (meta / "stats.json").write_text(json.dumps({"action": {
            "count": [1000], "min": [0.0] * 6, "max": [1001.0] * 6,
            "mean": [200.8] * 6, "std": [399.6] * 6,
        }}))
        for subdir, filename in (("data", "file.parquet"), ("videos", "file.mp4")):
            directory = self.clean / subdir
            directory.mkdir()
            (directory / filename).touch()

    def test_dry_run_preserves_fixed_episode_order_and_never_writes(self):
        result = subprocess.run(
            [sys.executable, str(LAUNCHER), "--repo-dir", str(self.root), "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        args = dict(arg[2:].split("=", 1) for arg in plan["command"][2:])
        self.assertEqual(args["policy.type"], "diffusion")
        self.assertEqual((args["policy.horizon"], args["policy.n_obs_steps"],
                          args["policy.n_action_steps"]), ("16", "2", "8"))
        self.assertEqual((args["steps"], args["batch_size"], args["eval_steps"],
                          args["save_freq"]), ("50000", "8", "2500", "5000"))
        episodes = json.loads(args["dataset.episodes"])
        self.assertEqual(episodes[-5:], [26, 32, 47, 19, 43])
        self.assertEqual(len(episodes), 45)
        self.assertTrue(set(episodes).isdisjoint({14, 46, 40, 25, 29}))
        self.assertNotIn("policy.path", args)
        self.assertEqual(plan["training_frames"], 800)
        self.assertFalse((self.root / "outputs/training_datasets").exists())
        self.assertFalse((self.root / "outputs/train").exists())
        self.assertFalse((self.root / "outputs/train_logs").exists())

    def test_changed_split_is_rejected_even_if_still_a_valid_partition(self):
        path = self.clean / "meta/split.json"
        split = json.loads(path.read_text())
        split["train"][0], split["test"][0] = split["test"][0], split["train"][0]
        path.write_text(json.dumps(split))
        with self.assertRaisesRegex(ValueError, "ACT split"):
            self.launcher.build_plan(self.root)

    def test_visual_config_does_not_mix_group_norm_with_pretrained_batch_norm(self):
        import draccus
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

        plan = self.launcher.build_plan(self.root)
        policy_args = [arg.replace("--policy.", "--", 1)
                       for arg in plan["command"][2:]
                       if arg.startswith("--policy.") and not arg.startswith("--policy.type=")]
        config = draccus.parse(DiffusionConfig, args=policy_args)
        self.assertTrue(config.use_group_norm)
        self.assertIsNone(config.pretrained_backbone_weights,
                          "GroupNorm must not use the default pretrained BatchNorm backbone")

    def test_multiple_tasks_are_rejected_before_leaving_out_validation(self):
        path = self.clean / "meta/episodes/chunk-000/file-000.parquet"
        rows = pq.read_table(path).to_pylist()
        rows[26]["tasks"] = ["different task"]
        pq.write_table(pa.Table.from_pylist(rows), path)
        with self.assertRaisesRegex(ValueError, "one task"):
            self.launcher.build_plan(self.root)

    def test_existing_outputs_are_preserved(self):
        plan = self.launcher.build_plan(self.root)
        for key in ("run_dir", "training_root", "log_path", "contract_path"):
            with self.subTest(key=key):
                path = Path(plan[key])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("user-owned output")
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    self.launcher.check_outputs(plan)
                self.assertEqual(path.read_text(), "user-owned output")
                path.unlink()

    def test_training_failure_exit_code_and_log_are_preserved(self):
        log = self.root / "training.log"
        code = self.launcher.run_logged(
            [sys.executable, "-c", "print('training failed'); raise SystemExit(7)"],
            log, self.root,
        )
        self.assertEqual(code, 7)
        self.assertIn("training failed", log.read_text())

    def test_training_view_uses_only_train_stats_and_does_not_modify_source(self):
        before = (self.clean / "meta/stats.json").read_bytes()
        helper = self.root / "scripts/datasets/prepare_split_stats.py"
        helper.parent.mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/datasets" / helper.name, helper)
        package = self.root / "src/drawer_edge_pipeline"
        package.mkdir(parents=True)
        for name in ("__init__.py", "splits.py"):
            shutil.copy2(ROOT / "src/drawer_edge_pipeline" / name, package / name)
        plan = self.launcher.build_plan(self.root)
        self.launcher.prepare_training_view(plan)
        training = Path(plan["training_root"])
        stats = json.loads((training / "meta/stats.json").read_text())
        self.assertEqual(stats["action"]["count"], [800])
        self.assertEqual(stats["action"]["mean"], [1.0] * 6)
        self.assertEqual(stats["action"]["max"], [2.0] * 6)
        self.assertEqual((self.clean / "meta/stats.json").read_bytes(), before)
        for subdir in ("data", "videos"):
            self.assertTrue((training / subdir).is_symlink())
            self.assertEqual((training / subdir).resolve(), (self.clean / subdir).resolve())

    def test_preflight_checks_runtime_but_does_not_prepare_or_start(self):
        with patch.object(sys, "argv", [str(LAUNCHER), "--repo-dir", str(self.root), "--preflight"]), \
                patch.object(self.launcher, "check_runtime", return_value={"cuda_device": "test"}), \
                patch.object(self.launcher, "check_disk", return_value=30.0):
            result = self.launcher.main()
        self.assertEqual(result, 0)
        self.assertFalse((self.root / "outputs/training_datasets").exists())
        self.assertFalse((self.root / "outputs/train_logs").exists())

    def test_wrong_camera_shape_is_rejected(self):
        path = self.clean / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["observation.images.wrist"]["shape"] = [240, 320, 3]
        path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "feature shape"):
            self.launcher.build_plan(self.root)

    def test_low_disk_stops_without_creating_outputs(self):
        plan = self.launcher.build_plan(self.root)
        usage = shutil._ntuple_diskusage(100 * 1024**3, 99 * 1024**3, 1024**3)
        with patch.object(self.launcher.shutil, "disk_usage", return_value=usage):
            with self.assertRaisesRegex(ValueError, "20 GiB"):
                self.launcher.check_disk(self.root)
        self.assertFalse(Path(plan["training_root"]).exists())

    def test_unknown_arguments_fail_instead_of_starting_training(self):
        result = subprocess.run([sys.executable, str(LAUNCHER), "--stepps=50000"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
