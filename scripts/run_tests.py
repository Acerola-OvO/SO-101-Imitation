#!/usr/bin/env python3
"""Run repository software tests with temporary, offline HF/plotting caches.

Run from a clean checkout/export: unittest discovers every test in tests/.
Does not install dependencies, load weights or start hardware.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='so101-tests-') as temp:
        cache = Path(temp)
        env = dict(os.environ)
        env.update({
            'HF_HOME': str(cache/'hf'),
            'HF_HUB_CACHE': str(cache/'hf/hub'),
            'HUGGINGFACE_HUB_CACHE': str(cache/'hf/hub'),
            'HF_DATASETS_CACHE': str(cache/'hf/datasets'),
            'HF_LEROBOT_HOME': str(cache/'hf/lerobot'),
            'MPLCONFIGDIR': str(cache/'mpl'),
            'XDG_CACHE_HOME': str(cache/'cache'),
            'TORCH_HOME': str(cache/'torch'),
            'HF_HUB_OFFLINE': '1',
            'HF_DATASETS_OFFLINE': '1',
            'HF_HUB_DISABLE_TELEMETRY': '1',
            'WANDB_MODE': 'disabled',
            'MPLBACKEND': 'Agg',
            'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONUTF8': '1',
        })
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.', '-v'],
            cwd=root, env=env,
        )
        return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
