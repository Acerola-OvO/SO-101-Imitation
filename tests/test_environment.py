import hashlib
import json
from pathlib import Path
import tempfile
import unittest


class EnvironmentTests(unittest.TestCase):
    def test_snapshot_works_without_git_and_records_actual_source_hash(self):
        from src.drawer_edge_pipeline.environment import save_environment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scripts/training/train_drawer_edge50_act.sh"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"script-source")
            out = root / "environment.json"
            save_environment(root, out)
            payload = json.loads(out.read_text())
            self.assertIsNone(payload["git_commit"])
            self.assertEqual(payload["source_sha256"][str(source.relative_to(root))],
                             hashlib.sha256(b"script-source").hexdigest())
            self.assertTrue(payload["packages"]["torch"])

