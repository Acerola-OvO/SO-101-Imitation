"""Shared artifact IO; no model, data download, or hardware dependencies."""

import csv
import hashlib


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_metrics_csv(path, results, columns, *, episode_seed_from_run=False):
    """Keep caller-defined columns and each legacy writer's episode seed behavior."""
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for checkpoint in results:
            for run in checkpoint["seeds"]:
                base = {"checkpoint_step": checkpoint["step"], "seed": run["seed"]}
                writer.writerow({**base, "scope": "overall", **run["overall"]})
                for episode in run["episodes"]:
                    episode_base = base if episode_seed_from_run else {"checkpoint_step": checkpoint["step"]}
                    writer.writerow({**episode_base, "scope": "episode", **episode})


def evaluation_identity(family):
    """Fingerprint every local helper used by this evaluation family.

    DP/SmolVLA keep distinct protocols. Source hashes are generated for new runs,
    never substituted into historical evidence to make an old report pass.
    """
    from pathlib import Path
    evaluators = {
        'dp': ('evaluate_diffusion.py', 'evaluate_diffusion_heldout.py'),
        # SmolVLA still reuses DP's batch RNG/device synchronization helpers.
        'smolvla': ('evaluate_diffusion.py', 'evaluate_smolvla.py'),
    }
    if family not in evaluators:
        raise ValueError(f'Unknown evaluation family: {family}')
    root = Path(__file__).resolve().parent
    sources = ('artifacts.py', 'dataset_contract.py', 'metrics.py', 'splits.py', *evaluators[family])
    return {'id': f'so101-drawer-edge/{family}-offline-v2',
            'source_sha256': {name: file_hash(root/name) for name in sources}}


def require_evaluation_identity(validation, protocol, family):
    """Require both frozen validation and new test to match current v2 sources."""
    expected = evaluation_identity(family)
    if (validation['protocol'].get('evaluation_identity') != expected
            or protocol.get('evaluation_identity') != expected):
        raise ValueError('Evaluation source identity changed or legacy report; run fresh v2 validation before test')
