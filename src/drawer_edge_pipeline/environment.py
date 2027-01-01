"""Save runtime and source provenance, including for rsync-only server copies."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess

import torch


def save_environment(repo: Path, output: Path) -> None:
    files = ['scripts/training/train_drawer_edge50_act.sh', 'scripts/training/lerobot_train_latest_state.py',
             'src/drawer_edge_pipeline/training_report.py', 'src/drawer_edge_pipeline/evaluate_checkpoint.py',
             'src/drawer_edge_pipeline/environment.py']
    commit = None
    if shutil.which('git'):
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True)
        if result.returncode == 0:
            commit = result.stdout.strip()
    payload = {
        'python': platform.python_version(),
        'packages': {name: importlib.metadata.version(name) for name in ('lerobot', 'torch', 'torchvision', 'matplotlib')},
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'source_sha256': {name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files if (repo/name).is_file()},
        'git_commit': commit,
    }
    output.write_text(json.dumps(payload, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    save_environment(args.repo_dir, args.output)
