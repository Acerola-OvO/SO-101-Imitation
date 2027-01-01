"""Parse LeRobot ACT logs, rank checkpoints, and write persistent reports."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


EXPECTED_CHECKPOINT_STEPS = (3000, 6000, 9000, 12000, 15000)
BEST_MODEL_NAME = "drawer_edge50_act_clean_15k_best"
ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PROGRESS_PATTERN = re.compile(r"(?P<done>\d+)/(?P<total>\d+)\s*\[")
TRAIN_PATTERN = re.compile(
    r"step:(?P<step>\S+)\s+smpl:(?P<samples>\S+)\s+ep:(?P<episodes>\S+)\s+"
    r"epch:(?P<epochs>[-+.\deE]+)\s+loss:(?P<loss>[-+.\deE]+)\s+"
    r"grdn:(?P<grad_norm>[-+.\deE]+)\s+lr:(?P<lr>[-+.\deE]+)\s+"
    r"updt_s:(?P<update_s>[-+.\deE]+)\s+data_s:(?P<data_s>[-+.\deE]+)\s+"
    r"smp/s:(?P<samples_per_s>[-+.\deE]+)\s+mem_gb:(?P<gpu_mem_gb>[-+.\deE]+)\s+"
    r"l1_loss:(?P<l1_loss>[-+.\deE]+)\s+kld_loss:(?P<kld_loss>[-+.\deE]+)"
)
EVAL_PATTERN = re.compile(r"step\s+(?P<step>\d+):\s+eval_loss=(?P<eval_loss>[-+.\deE]+)")


@dataclass(frozen=True)
class TrainingMetric:
    step: int
    samples: int
    episodes: int
    epochs: float
    loss: float
    grad_norm: float
    lr: float
    update_s: float
    data_s: float
    samples_per_s: float
    gpu_mem_gb: float
    l1_loss: float
    kld_loss: float


@dataclass(frozen=True)
class CheckpointMetric:
    step: int
    train_loss: float
    eval_loss: float
    grad_norm: float
    l1_loss: float
    kld_loss: float


def _compact_number(value: str) -> int:
    value = value.strip().upper().replace(",", "")
    multiplier = 1
    if value.endswith("K"):
        multiplier = 1000
        value = value[:-1]
    elif value.endswith("M"):
        multiplier = 1_000_000
        value = value[:-1]
    return int(round(float(value) * multiplier))


def parse_training_log(
    text: str,
    expected_checkpoint_steps: tuple[int, ...] = EXPECTED_CHECKPOINT_STEPS,
    *,
    expected_validation_steps: tuple[int, ...] | None = None,
    log_freq: int = 200,
) -> tuple[list[TrainingMetric], list[CheckpointMetric]]:
    """Extract periodic ACT metrics and required checkpoint validation losses."""

    training: list[TrainingMetric] = []
    eval_losses: dict[int, float] = {}
    for raw_line in text.splitlines():
        line = ANSI_PATTERN.sub("", raw_line)
        match = TRAIN_PATTERN.search(line)
        if match:
            progress = PROGRESS_PATTERN.search(line[: match.start()])
            step = int(round(int(progress.group("done")) / log_freq)) * log_freq if progress else _compact_number(match.group("step"))
            training.append(
                TrainingMetric(
                    step=step,
                    samples=_compact_number(match.group("samples")),
                    episodes=_compact_number(match.group("episodes")),
                    epochs=float(match.group("epochs")),
                    loss=float(match.group("loss")),
                    grad_norm=float(match.group("grad_norm")),
                    lr=float(match.group("lr")),
                    update_s=float(match.group("update_s")),
                    data_s=float(match.group("data_s")),
                    samples_per_s=float(match.group("samples_per_s")),
                    gpu_mem_gb=float(match.group("gpu_mem_gb")),
                    l1_loss=float(match.group("l1_loss")),
                    kld_loss=float(match.group("kld_loss")),
                )
            )
        eval_match = EVAL_PATTERN.search(line)
        if eval_match:
            eval_losses[int(eval_match.group("step"))] = float(eval_match.group("eval_loss"))

    if not training:
        raise ValueError("training log contains no ACT metric lines")
    expected_validation_steps = expected_validation_steps or expected_checkpoint_steps
    missing = [step for step in expected_validation_steps if step not in eval_losses]
    unexpected = sorted(set(eval_losses) - set(expected_validation_steps))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing validation steps {missing}")
        if unexpected:
            details.append(f"unexpected validation steps {unexpected}")
        raise ValueError("checkpoint validation mismatch: " + "; ".join(details))

    checkpoints: list[CheckpointMetric] = []
    for step in expected_checkpoint_steps:
        candidates = [metric for metric in training if metric.step <= step]
        nearest = max(candidates, key=lambda metric: metric.step) if candidates else min(
            training, key=lambda metric: abs(metric.step - step)
        )
        checkpoints.append(
            CheckpointMetric(
                step=step,
                train_loss=nearest.loss,
                eval_loss=eval_losses[step],
                grad_norm=nearest.grad_norm,
                l1_loss=nearest.l1_loss,
                kld_loss=nearest.kld_loss,
            )
        )
    return training, checkpoints


def rank_checkpoints(checkpoints: list[CheckpointMetric]) -> list[CheckpointMetric]:
    if not checkpoints:
        raise ValueError("cannot rank an empty checkpoint list")
    return sorted(checkpoints, key=lambda metric: (metric.eval_loss, metric.step))


def _write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_plot(path: Path, training: list[TrainingMetric], checkpoints: list[CheckpointMetric], validation: list[dict[str, object]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(13, 16), constrained_layout=True)
    steps = [row.step for row in checkpoints]
    x = list(range(len(steps)))
    axes[0].bar([v - .18 for v in x], [r.train_loss for r in checkpoints], .36, label="Train total (L1 + 10 KL)")
    axes[0].bar([v + .18 for v in x], [r.eval_loss for r in checkpoints], .36, label="Validation L1")
    axes[0].set_xticks(x, [f"{v/1000:g}K" for v in steps])
    axes[0].set_title("Checkpoint loss comparison (different train/eval objectives)")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    training_steps = [r.step for r in training]
    axes[1].plot(training_steps, [r.loss for r in training], label="Train total", alpha=.7)
    axes[1].plot(training_steps, [r.l1_loss for r in training], label="Train L1", alpha=.7)
    axes[1].plot([r['step'] for r in validation], [r['eval_loss'] for r in validation], 'o-', label="Validation L1")
    axes[1].set_title("Learning curves over all logged steps")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[2].plot(training_steps, [r.l1_loss for r in training], label="Train L1")
    axes[2].plot([r['step'] for r in validation], [r['eval_loss'] for r in validation], 'o-', label="Validation L1")
    axes[2].set_ylim(0, max(float(r['eval_loss']) for r in validation) * 1.3)
    axes[2].set_title("Action loss detail (same L1 objective; train dropout still differs)")
    axes[2].set_ylabel("L1 loss")
    axes[2].legend()
    axes[3].plot(training_steps, [r.grad_norm for r in training], color="purple", label="Gradient norm before clipping")
    axes[3].set_ylabel("Gradient norm")
    axes[3].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    for ax in axes[1:]:
        ax.set_xlabel("Training updates")
    fig.suptitle(f"SO-101 ACT {max(steps)//1000}K: from-scratch training", fontsize=16)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _checkpoint_dir(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"{step:06d}" / "pretrained_model"


def _markdown_report(
    training: list[TrainingMetric],
    ranked: list[CheckpointMetric],
    trim_records: list[dict[str, object]],
    config: dict[str, object],
    selected_path: Path,
) -> str:
    original_frames = sum(int(row["original_length"]) for row in trim_records)
    clean_frames = sum(int(row["new_length"]) for row in trim_records)
    lines = [
        f"# Drawer-edge ACT {max(row.step for row in ranked)//1000}K training report",
        "",
        "## Dataset",
        "",
        f"- Episodes: {len(trim_records)}",
        f"- Frames: {original_frames} → {clean_frames}",
        "- Split: 40 train / 5 validation / 5 final test",
        "",
        "## Checkpoint ranking",
        "",
        "| Rank | Step | Train loss | Validation loss | Gradient norm | L1 loss | KL loss |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {row.step} | {row.train_loss:.4f} | {row.eval_loss:.4f} | "
            f"{row.grad_norm:.4f} | {row.l1_loss:.4f} | {row.kld_loss:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Selected checkpoint: `{selected_path}`",
            "",
            "## Training configuration",
            "",
            "```json",
            json.dumps(config, indent=2, ensure_ascii=False),
            "```",
            "",
            f"Logged training rows: {len(training)}",
            "",
        ]
    )
    return "\n".join(lines)


def write_training_artifacts(
    run_dir: Path, raw_log: Path, trim_report: Path, *,
    expected_checkpoint_steps: tuple[int, ...] = EXPECTED_CHECKPOINT_STEPS,
    expected_validation_steps: tuple[int, ...] | None = None,
    best_model_name: str = BEST_MODEL_NAME,
) -> Path:
    """Create all pre-test reports and copy the validation-selected model."""

    outputs_dir = run_dir.parent.parent
    if Path(best_model_name).name != best_model_name:
        raise ValueError("best model name must be a directory name")
    selected_model_dir = outputs_dir / "models" / best_model_name
    if selected_model_dir.exists():
        raise FileExistsError(f"selected model destination already exists: {selected_model_dir}")
    log_text = raw_log.read_text(encoding="utf-8", errors="replace")
    training, checkpoints = parse_training_log(log_text, expected_checkpoint_steps, expected_validation_steps=expected_validation_steps)
    validation = [{"step": int(m.group("step")), "eval_loss": float(m.group("eval_loss"))} for m in EVAL_PATTERN.finditer(ANSI_PATTERN.sub("", log_text))]
    ranked = rank_checkpoints(checkpoints)
    for row in checkpoints:
        model_path = _checkpoint_dir(run_dir, row.step) / "model.safetensors"
        if not model_path.is_file():
            raise FileNotFoundError(f"checkpoint model missing: {model_path}")

    selected_checkpoint = _checkpoint_dir(run_dir, ranked[0].step)
    reports = run_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    _write_csv(reports / "training_metrics.csv", [asdict(row) for row in training], list(asdict(training[0])))
    _write_csv(reports / "validation_metrics.csv", validation, ["step", "eval_loss"])
    checkpoint_rows = []
    for rank, row in enumerate(ranked, start=1):
        checkpoint_rows.append(
            {
                "rank": rank,
                **asdict(row),
                "checkpoint": str(_checkpoint_dir(run_dir, row.step)),
            }
        )
    checkpoint_fields = [
        "rank",
        "step",
        "train_loss",
        "eval_loss",
        "grad_norm",
        "l1_loss",
        "kld_loss",
        "checkpoint",
    ]
    _write_csv(reports / "checkpoint_metrics.csv", checkpoint_rows, checkpoint_fields)
    ranking_payload = {
        "selection_metric": "validation_loss",
        "tie_break": "earlier_step",
        "selected_step": ranked[0].step,
        "selected_checkpoint": str(selected_checkpoint),
        "ranking": checkpoint_rows,
    }
    (reports / "checkpoint_ranking.json").write_text(
        json.dumps(ranking_payload, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(raw_log, reports / "training.log")
    _write_plot(reports / "checkpoint_comparison.png", training, checkpoints, validation)

    trim_records = json.loads(trim_report.read_text(encoding="utf-8"))
    config_path = run_dir / "train_config.json"
    if not config_path.is_file():
        config_path = selected_checkpoint / "train_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    (reports / "report.md").write_text(
        _markdown_report(training, ranked, trim_records, config, selected_checkpoint), encoding="utf-8"
    )

    selected_model_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(selected_checkpoint, selected_model_dir)

    print("Checkpoint ranking (lower validation loss is better):")
    print("rank  step   train_loss  eval_loss  grad_norm")
    for rank, row in enumerate(ranked, start=1):
        print(f"{rank:>4}  {row.step:>5}  {row.train_loss:>10.4f}  {row.eval_loss:>9.4f}  {row.grad_norm:>9.4f}")
    print(f"Selected checkpoint: {selected_checkpoint}")
    print(f"Report directory: {reports}")
    print(f"Selected model copy: {selected_model_dir}")
    return selected_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--raw-log", type=Path, required=True)
    parser.add_argument("--trim-report", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", default=",".join(map(str, EXPECTED_CHECKPOINT_STEPS)))
    parser.add_argument("--validation-steps")
    parser.add_argument("--best-model-name", default=BEST_MODEL_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoints = tuple(int(step) for step in args.checkpoint_steps.split(","))
    validations = tuple(int(step) for step in args.validation_steps.split(",")) if args.validation_steps else checkpoints
    write_training_artifacts(args.run_dir, args.raw_log, args.trim_report, expected_checkpoint_steps=checkpoints,
                             expected_validation_steps=validations, best_model_name=args.best_model_name)


if __name__ == "__main__":
    main()
