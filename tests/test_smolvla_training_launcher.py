"""Public-checkout tests: no robot, GPU, Hub downloads or private recordings."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/training/train_drawer_edge50_smolvla.py"
TASK = "Approach the drawer edge, grasp it, release it, and return to the initial pose."
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
         "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


class SmolVLALauncherTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "SmolVLA launcher is not implemented")
        spec = importlib.util.spec_from_file_location("smolvla_launcher", SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clean = self.root / "outputs/datasets/so101_drawer_edge_grasp_50ep_clean_v2_20260930"
        meta = self.clean / "meta"
        (meta / "episodes/chunk-000").mkdir(parents=True)
        fixed = json.loads((ROOT / "configs/splits/drawer_edge50_split_20260930.json").read_text())
        source = self.root / "configs/splits/drawer_edge50_split_20260930.json"
        source.parent.mkdir(parents=True)
        shutil.copy2(ROOT / "configs/splits" / source.name, source)
        (meta / "split.json").write_text(json.dumps({**fixed, "dataset": self.clean.name}))
        info = {"total_episodes": 50, "fps": 30, "features": {
            "action": {"shape": [6], "names": NAMES},
            "observation.state": {"shape": [6], "names": NAMES},
            "observation.images.wrist": {"shape": [480, 640, 3]},
            "observation.images.top": {"shape": [480, 640, 3]},
        }}
        (meta / "info.json").write_text(json.dumps(info))
        pq.write_table(pa.Table.from_pylist([{"task_index": 0, "task": TASK}]), meta / "tasks.parquet")
        rows = []
        for i in range(50):
            mean = 1.0 if i in fixed["train"] else 1000.0
            row = {"episode_index": i, "length": 60, "tasks": [TASK]}
            for feature in ["action", "observation.state"]:
                row.update({f"stats/{feature}/count": [60], f"stats/{feature}/mean": [mean] * 6,
                            f"stats/{feature}/std": [0.5] * 6, f"stats/{feature}/min": [mean - 1] * 6,
                            f"stats/{feature}/max": [mean + 1] * 6})
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows), meta / "episodes/chunk-000/file-000.parquet")
        (meta / "stats.json").write_text(json.dumps({"action": {"count": [3000]}}))
        for subdir, filename in [("data", "file.parquet"), ("videos", "file.mp4")]:
            (self.clean / subdir).mkdir()
            (self.clean / subdir / filename).touch()

    def test_dry_run_preserves_holdout_and_never_writes_or_downloads(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--repo-dir", str(self.root), "--dry-run"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        args = dict(arg[2:].split("=", 1) for arg in plan["command"][2:])
        self.assertNotIn("policy.type", args)
        self.assertIn("smolvla_base", args["policy.path"])
        self.assertEqual(args["steps"], "20000")
        self.assertEqual(args["batch_size"], "8")
        self.assertEqual(args["policy.chunk_size"], "50")
        self.assertEqual(args["policy.n_action_steps"], "50")
        self.assertEqual(args["policy.load_vlm_weights"], "false")
        selected = json.loads(args["dataset.episodes"])
        self.assertEqual(selected[-5:], [26, 32, 47, 19, 43])
        self.assertEqual(len(selected), 45)
        self.assertTrue(set(selected).isdisjoint({14, 46, 40, 25, 29}))
        self.assertEqual(plan["training_frames"], 2400)
        self.assertEqual(plan["task"], TASK)
        self.assertFalse((self.root / "outputs/train").exists())
        self.assertFalse((self.root / "outputs/pretrained").exists())

    def test_two_camera_override_parses_without_inventing_missing_views(self):
        import draccus
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        plan = self.module.build_plan(self.root)
        overrides = [arg.replace("--policy.", "--", 1) for arg in plan["command"][2:]
                     if arg.startswith("--policy.") and not arg.startswith("--policy.path=")]
        with draccus.config_type("json"):
            config = draccus.parse(SmolVLAConfig, args=overrides)
        self.assertEqual(list(config.image_features), ["observation.images.camera1", "observation.images.camera2"])
        self.assertEqual(config.empty_cameras, 0)
        self.assertEqual(config.max_action_dim, 32)
        self.assertTrue(config.train_expert_only)
        self.assertTrue(config.freeze_vision_encoder)
        self.assertTrue(config.train_state_proj)
        self.assertEqual(config.n_obs_steps, 1)
        self.assertEqual(config.num_steps, 10)
        mapping = plan["rename_map"]
        self.assertEqual(mapping, {"observation.images.top": "observation.images.camera1",
                                   "observation.images.wrist": "observation.images.camera2"})

    def test_shared_artifact_source_changes_invalidate_training_contract(self):
        source = self.root / 'src/drawer_edge_pipeline/artifacts.py'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('first-version')
        first = self.module.build_plan(self.root)
        key = 'src/drawer_edge_pipeline/artifacts.py'
        self.assertIn(key, first['source_sha256'])
        source.write_text('second-version')
        second = self.module.build_plan(self.root)
        self.assertNotEqual(self.module.contract_digest(first), self.module.contract_digest(second))

    def test_joint_reordering_is_rejected(self):
        path = self.clean / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["action"]["names"] = NAMES[::-1]
        path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "joint order"):
            self.module.build_plan(self.root)

    def test_actual_training_parser_resolves_runtime_annotation_and_pretrained_overrides(self):
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.configs.types import FeatureType, PolicyFeature
        plan = self.module.build_plan(self.root)
        base = Path(plan["base_dir"])
        original = SmolVLAConfig(input_features={
            f"observation.images.camera{i}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256))
            for i in [1, 2, 3]})
        original.save_pretrained(base)
        for name in ["model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]:
            (base / name).write_bytes(b"placeholder")
        original_bytes = (base / "config.json").read_bytes()
        self.module.prepare_policy_view(plan)
        self.assertEqual(original_bytes, (base / "config.json").read_bytes())
        command = [arg.replace("--policy.device=cuda", "--policy.device=cpu")
                   for arg in plan["command"]]
        previous = sys.argv
        cfg = self.module.parse_training_config(command)
        self.assertIs(sys.argv, previous)
        self.assertEqual(cfg.steps, 20000)
        self.assertEqual(cfg.policy.chunk_size, 50)
        self.assertEqual(list(cfg.policy.image_features), list(self.module.CAMERAS.values()))
        self.assertAlmostEqual(cfg.optimizer.lr, 0.0001)

    def test_wrong_language_task_is_rejected(self):
        pq.write_table(pa.Table.from_pylist([{"task_index": 0, "task": "pick up glue"}]),
                       self.clean / "meta/tasks.parquet")
        with self.assertRaisesRegex(ValueError, "task text"):
            self.module.build_plan(self.root)

    def test_stats_view_excludes_validation_extremes_and_preserves_source(self):
        helper = self.root / "scripts/datasets/prepare_split_stats.py"
        helper.parent.mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/datasets" / helper.name, helper)
        package = self.root / "src/drawer_edge_pipeline"
        package.mkdir(parents=True)
        for name in ["__init__.py", "splits.py"]:
            shutil.copy2(ROOT / "src/drawer_edge_pipeline" / name, package / name)
        plan = self.module.build_plan(self.root)
        source = (self.clean / "meta/stats.json").read_bytes()
        self.module.prepare_training_view(plan)
        stats = json.loads((Path(plan["training_root"]) / "meta/stats.json").read_text())
        self.assertEqual(stats["action"]["mean"], [1.0] * 6)
        self.assertEqual(stats["action"]["count"], [2400])
        self.assertEqual((self.clean / "meta/stats.json").read_bytes(), source)
        self.assertTrue((Path(plan["training_root"]) / "videos").is_symlink())

    def test_existing_training_outputs_cannot_be_overwritten(self):
        plan = self.module.build_plan(self.root)
        for key in ["training_root", "run_dir", "log_path", "contract_path"]:
            path = Path(plan[key])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("existing")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                self.module.check_outputs(plan)
            self.assertEqual(path.read_text(), "existing")
            path.unlink()

    def test_formal_training_requires_matching_successful_smoke_report(self):
        plan = self.module.build_plan(self.root)
        with self.assertRaisesRegex(ValueError, "smoke"):
            self.module.check_smoke_gate(plan, {"lerobot": "0.6.1"})
        report = {"success": True, "contract_sha256": "wrong", "packages": {"lerobot": "0.6.1"}}
        path = Path(plan["smoke_report"])
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.module.check_smoke_gate(plan, {"lerobot": "0.6.1"})
        report["contract_sha256"] = self.module.contract_digest(plan)
        base = Path(plan["base_dir"])
        base.mkdir(parents=True)
        (base / "model.safetensors").write_bytes(b"weights")
        (base / "config.json").write_text("{}")
        (base / "policy_preprocessor.json").write_text("{}")
        (base / "policy_postprocessor.json").write_text("{}")
        report["base_artifacts_sha256"] = {
            path.name: self.module.sha256(path) for path in base.iterdir()}
        self.module.prepare_policy_view(plan)
        report["policy_artifacts_sha256"] = self.module.base_artifact_hashes(Path(plan["policy_dir"]))
        path.write_text(json.dumps(report))
        self.module.check_smoke_gate(plan, {"lerobot": "0.6.1"})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.module.check_smoke_gate(plan, {"lerobot": "0.6.2"})
        (base / "policy_preprocessor.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "changed"):
            self.module.check_smoke_gate(plan, {"lerobot": "0.6.1"})

    def test_changed_dataset_invalidates_successful_smoke_gate(self):
        before = self.module.contract_digest(self.module.build_plan(self.root))
        path = self.clean / "meta/info.json"
        info = json.loads(path.read_text())
        info["recording_revision"] = "different"
        path.write_text(json.dumps(info))
        after = self.module.contract_digest(self.module.build_plan(self.root))
        self.assertNotEqual(before, after)

    def test_changed_recordings_invalidate_smoke_contract(self):
        for path in [self.clean / "data/file.parquet", self.clean / "videos/file.mp4"]:
            before = self.module.contract_digest(self.module.build_plan(self.root))
            path.write_bytes(b"corrected recording")
            after = self.module.contract_digest(self.module.build_plan(self.root))
            self.assertNotEqual(before, after)

    def test_default_and_unknown_mode_never_start_training(self):
        for args in [[], ["--stepps=20000"]]:
            result = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)

    def test_logging_propagates_child_failure(self):
        with contextlib.redirect_stdout(io.StringIO()):
            code = self.module.run_logged([sys.executable, "-c", "print('failed'); exit(7)"],
                                          self.root / "failed.log", self.root)
        self.assertEqual(code, 7)
        self.assertIn("failed", (self.root / "failed.log").read_text())


if __name__ == "__main__":
    unittest.main()
