"""Exercise the real runner in a tiny isolated test repository."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_tests.py'


class TestRunnerTests(unittest.TestCase):
    def run_fixture(self, source):
        self.assertTrue(SCRIPT.is_file(), 'Isolated test runner is missing')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root/'scripts/run_tests.py'
            script.parent.mkdir(parents=True)
            shutil.copy2(SCRIPT, script)
            (root/'tests').mkdir()
            (root/'tests/__init__.py').write_text('')
            (root/'tests/test_fixture.py').write_text(source)
            env = dict(os.environ, HF_HOME='/invalid/inherited', MPLCONFIGDIR='/invalid/inherited',
                       HF_HUB_OFFLINE='0', HF_DATASETS_OFFLINE='0')
            result = subprocess.run([sys.executable, str(script)], cwd=tempfile.gettempdir(),
                                    env=env, capture_output=True, text=True)
            evidence = json.loads((root/'evidence.json').read_text()) if (root/'evidence.json').exists() else None
            return result, evidence

    def test_isolates_caches_before_import_and_cleans_up(self):
        result, evidence = self.run_fixture('''import json, os, pathlib, unittest
keys = ['HF_HOME','HF_HUB_CACHE','HF_DATASETS_CACHE','MPLCONFIGDIR','XDG_CACHE_HOME']
values = {k: os.environ[k] for k in keys}
for value in values.values():
    pathlib.Path(value).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(value)/'probe').write_text('cache')
assert os.environ['HF_HUB_OFFLINE'] == os.environ['HF_DATASETS_OFFLINE'] == '1'
assert os.environ['MPLBACKEND'] == 'Agg'
pathlib.Path('evidence.json').write_text(json.dumps(values))
class Fixture(unittest.TestCase):
    def test_ok(self): pass
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(evidence), 5)
        self.assertTrue(all(not Path(p).exists() for p in evidence.values()))
        self.assertTrue(all('/invalid/' not in p for p in evidence.values()))
        self.assertIn('Ran 1 test', result.stderr)

    def test_propagates_failure_and_cleans_up(self):
        result, evidence = self.run_fixture('''import json, os, pathlib, unittest
pathlib.Path('evidence.json').write_text(json.dumps({'cache': os.environ['HF_HOME']}))
class Fixture(unittest.TestCase):
    def test_failure(self): self.fail('intentional fixture failure')
''')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('intentional fixture failure', result.stderr)
        self.assertFalse(Path(evidence['cache']).exists())
