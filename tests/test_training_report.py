from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.drawer_edge_pipeline.training_report import (
    EXPECTED_CHECKPOINT_STEPS,
    parse_training_log,
    rank_checkpoints,
    write_training_artifacts,
)


def metric_line(step: int, loss: float, grad: float = 20.0) -> str:
    return (
        f"Training: 20%|  {step - 1}/15000 [00:01<00:10, 14.8step/s]"
        f"\x1b[32mINFO 2026-09-30 12:00:00 ot_train.py:641 "
        f"step:{step // 1000}K smpl:{step * 8 // 1000}K ep:49 epch:1.22 "
        f"loss:{loss:.3f} grdn:{grad:.3f} lr:1.0e-05 updt_s:0.066 "
        "data_s:0.001 smp/s:119 mem_gb:3.75 l1_loss:0.152 kld_loss:0.005\x1b[0m"
    )


def complete_log(eval_losses: tuple[float, ...] = (0.31, 0.26, 0.24, 0.25, 0.27)) -> str:
    lines: list[str] = []
    for index, (step, eval_loss) in enumerate(zip(EXPECTED_CHECKPOINT_STEPS, eval_losses, strict=True)):
        lines.append(metric_line(step, loss=0.50 - index * 0.05, grad=30.0 - index))
        lines.append(f"INFO 2026-09-30 12:00:01 ot_train.py:673 step {step}: eval_loss={eval_loss:.4f}")
    return "\n".join(lines)


class TrainingLogTests(unittest.TestCase):
    def test_progress_updated_before_log_does_not_shift_metric_to_next_step(self) -> None:
        text = complete_log().replace("2999/15000", "3000/15000")
        training, _ = parse_training_log(text)
        self.assertEqual(training[0].step, 3000)

    def test_validation_frequency_can_be_higher_than_checkpoint_frequency(self) -> None:
        steps = tuple(range(5000, 50001, 5000))
        validation = tuple(range(2500, 50001, 2500))
        text = "\n".join(
            metric_line(step - step % 200, 0.2)
            + f"\nINFO step {step}: eval_loss={0.3 + step / 1e6}"
            for step in validation
        )
        _, checkpoints = parse_training_log(text, steps, expected_validation_steps=validation)
        self.assertEqual([row.step for row in checkpoints], list(steps))

    def test_parses_real_metric_fields_and_progress_step(self) -> None:
        training, checkpoints = parse_training_log(complete_log(), EXPECTED_CHECKPOINT_STEPS)

        self.assertEqual(training[0].step, 3000)
        self.assertEqual(training[0].samples, 24000)
        self.assertAlmostEqual(training[0].loss, 0.5)
        self.assertAlmostEqual(training[0].grad_norm, 30.0)
        self.assertAlmostEqual(training[0].lr, 1e-5)
        self.assertAlmostEqual(training[0].l1_loss, 0.152)
        self.assertAlmostEqual(training[0].kld_loss, 0.005)
        self.assertEqual(checkpoints[2].step, 9000)
        self.assertAlmostEqual(checkpoints[2].train_loss, 0.4)
        self.assertAlmostEqual(checkpoints[2].eval_loss, 0.24)

    def test_parses_compact_numbers_without_progress_prefix(self) -> None:
        text = metric_line(10000, 0.2).split("INFO", 1)[1]
        padded = "\n".join(
            [
                metric_line(step, 0.4)
                + f"\nINFO step {step}: eval_loss=0.3"
                for step in EXPECTED_CHECKPOINT_STEPS[:-1]
            ]
            + ["INFO" + text, "INFO step 15000: eval_loss=0.2"]
        )
        training, _ = parse_training_log(padded, EXPECTED_CHECKPOINT_STEPS)
        self.assertEqual(training[-1].step, 10000)
        self.assertEqual(training[-1].samples, 80000)

    def test_ranks_by_eval_loss_then_earlier_step(self) -> None:
        _, checkpoints = parse_training_log(
            complete_log((0.30, 0.25, 0.25, 0.28, 0.29)), EXPECTED_CHECKPOINT_STEPS
        )
        ranked = rank_checkpoints(checkpoints)
        self.assertEqual([row.step for row in ranked[:2]], [6000, 9000])

    def test_rejects_missing_checkpoint_validation(self) -> None:
        incomplete = "\n".join(complete_log().splitlines()[:-2])
        with self.assertRaisesRegex(ValueError, "15000"):
            parse_training_log(incomplete, EXPECTED_CHECKPOINT_STEPS)


class TrainingArtifactTests(unittest.TestCase):
    def test_50k_reports_keep_all_twenty_validations_and_rank_ten_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, raw_log, trim = self.make_run_tree(root)
            checkpoints = tuple(range(5000, 50001, 5000))
            validation = tuple(range(2500, 50001, 2500))
            for step in checkpoints:
                model = run / "checkpoints" / f"{step:06d}" / "pretrained_model"
                model.mkdir(parents=True, exist_ok=True)
                (model / "model.safetensors").write_bytes(f"model-{step}".encode())
            raw_log.write_text("\n".join(
                metric_line(step - step % 200, 0.2)
                + f"\nINFO step {step}: eval_loss={0.3 + abs(step-20000)/1e6}"
                for step in validation
            ))
            with redirect_stdout(io.StringIO()):
                selected = write_training_artifacts(
                    run, raw_log, trim,
                    expected_checkpoint_steps=checkpoints,
                    expected_validation_steps=validation,
                    best_model_name="drawer_edge50_act_clean_50k_best",
                )
            self.assertEqual(selected.parent.name, "020000")
            ranking = json.loads((run / "reports/checkpoint_ranking.json").read_text())
            self.assertEqual(len(ranking["ranking"]), 10)
            with (run / "reports/validation_metrics.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 20)
            self.assertIn("50K", (run / "reports/report.md").read_text())
            self.assertTrue((root / "outputs/models/drawer_edge50_act_clean_50k_best/model.safetensors").is_file())

    def make_run_tree(self, root: Path) -> tuple[Path, Path, Path]:
        run_dir = root / "outputs" / "train" / "drawer_edge50_act_clean_chunk100_action100_15k_20260930"
        for step in EXPECTED_CHECKPOINT_STEPS:
            model_dir = run_dir / "checkpoints" / f"{step:06d}" / "pretrained_model"
            model_dir.mkdir(parents=True)
            (model_dir / "model.safetensors").write_bytes(f"model-{step}".encode())
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
        (run_dir / "train_config.json").write_text(
            json.dumps({"steps": 15000, "batch_size": 8, "policy": {"chunk_size": 100}}),
            encoding="utf-8",
        )
        raw_log = root / "outputs" / "train_logs" / "training.log"
        raw_log.parent.mkdir(parents=True)
        raw_log.write_text(complete_log(), encoding="utf-8")
        trim_report = root / "trim_report.json"
        trim_report.write_text(
            json.dumps(
                [
                    {"original_length": 500, "new_length": 350},
                    {"original_length": 480, "new_length": 340},
                ]
            ),
            encoding="utf-8",
        )
        return run_dir, raw_log, trim_report

    def test_writes_ranked_artifacts_plot_and_selected_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, raw_log, trim_report = self.make_run_tree(root)
            output = io.StringIO()

            with redirect_stdout(output):
                selected = write_training_artifacts(run_dir, raw_log, trim_report)

            reports = run_dir / "reports"
            ranking = json.loads((reports / "checkpoint_ranking.json").read_text())
            with (reports / "training_metrics.csv").open(newline="") as handle:
                training_header = next(csv.reader(handle))
            with (reports / "checkpoint_metrics.csv").open(newline="") as handle:
                checkpoint_header = next(csv.reader(handle))
            markdown = (reports / "report.md").read_text()

            self.assertEqual(training_header[:5], ["step", "samples", "episodes", "epochs", "loss"])
            self.assertEqual(
                checkpoint_header,
                ["rank", "step", "train_loss", "eval_loss", "grad_norm", "l1_loss", "kld_loss", "checkpoint"],
            )
            self.assertEqual(ranking["selected_step"], 9000)
            self.assertEqual(selected.name, "pretrained_model")
            self.assertTrue((root / "outputs" / "models" / "drawer_edge50_act_clean_15k_best" / "model.safetensors").is_file())
            self.assertGreater((reports / "checkpoint_comparison.png").stat().st_size, 1000)
            self.assertEqual((reports / "training.log").read_text(), raw_log.read_text())
            self.assertIn("| 1 | 9000 |", markdown)
            self.assertIn("Selected checkpoint", output.getvalue())
            self.assertIn("9000", output.getvalue())

    def test_rejects_existing_selected_model_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, raw_log, trim_report = self.make_run_tree(root)
            selected_dir = root / "outputs" / "models" / "drawer_edge50_act_clean_15k_best"
            selected_dir.mkdir(parents=True)

            with self.assertRaisesRegex(FileExistsError, "selected model"):
                write_training_artifacts(run_dir, raw_log, trim_report)


if __name__ == "__main__":
    unittest.main()
