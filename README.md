# SO-101 Imitation

English | [中文](README_zh.md) | [日本語](README_ja.md)

![A demonstration: fetching a box from a drawer](media/preview.webp)

Imitation learning on an SO-101 arm, end to end: recording demonstrations, cleaning the data, training three policies, offline evaluation and running on the real robot. Built on [LeRobot](https://github.com/huggingface/lerobot) 0.6.1. Web page: [acerola-ovo.github.io/SO-101-Imitation/](https://acerola-ovo.github.io/SO-101-Imitation/) (English, Chinese, Japanese).

## Fetching from a drawer

The target task has five moves in a row: grasp the drawer edge → open the drawer → take out a small box → close the drawer → put the box in a given place. It is the longest and hardest of the three tasks, 18 to 25 seconds each time.

50 demonstrations were recorded on the real robot, and a first ACT model was trained on them for 10,000 steps. The picture above is one of the demonstrations, with a person moving the leader arm. The policies see a top camera, a wrist camera and the joint positions.

## Three tasks, from easy to hard

| Task | Date | Demonstrations | Length | Dataset |
|---|:---:|:---:|:---:|---|
| Moving a small box | 2026-09-07 | 20 | 4.8 min | [so101_glue_transfer_return_20ep_v1](https://huggingface.co/datasets/Acerola0v0/so101_glue_transfer_return_20ep_v1) |
| Grasping the drawer edge | 2026-09-30 | 50 | 12.9 min, 9.1 min after cleaning | [la-chouti-uncleaned](https://huggingface.co/datasets/Acerola0v0/la-chouti-uncleaned), [la-chouti-cleaned](https://huggingface.co/datasets/Acerola0v0/la-chouti-cleaned) |
| **Fetching from a drawer** | 2026-09-28 | 50 | 18.2 min | not public |

## On the real robot: grasping the drawer edge

The first move of the drawer task: approach the edge, grasp it, release it and return to the start. ACT policy, October 16, 2026, at most 20 seconds per run.

| Runs started | Completed | Grasped at the first try | Grasped after one retry | Recorded again | Mean recording |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 36 | 30 | 25 | 5 | 6 | 12.8 s |

The operator judged success. The 6 runs that were recorded again include failures and their reasons were not fully logged, so this is not a formal success rate. Every run: [`results/act_robot_runs.csv`](results/act_robot_runs.csv). Videos: [so101-eval-v1](https://huggingface.co/datasets/Acerola0v0/so101-eval-v1).

## Three policies

Trained on the 50 drawer edge demonstrations: 40 for training, 5 for validation, 5 for testing. The split is in [`results/split.json`](results/split.json).

| Policy | Training steps | Chosen model | Action error on the test set | How the error is computed |
|---|:---:|:---:|:---:|---|
| ACT | 50,000 | step 45,000 | 0.254 | L1 on standardized actions |
| Diffusion Policy | 50,000 | step 50,000 | 0.030 | MAE over the action range, first 8 steps |
| SmolVLA | 20,000 | step 15,000 | 0.052 | MAE over the action range, 50 steps |

The three errors are computed differently and cannot be compared with each other.

## Run the tests

They check the cleaning, splitting and evaluation code. No robot and no graphics card needed. Linux, Python 3.12.

```bash
pip install -r requirements-test.txt
python scripts/run_tests.py
```

## Train

Needs Linux and an NVIDIA graphics card. Datasets go in `outputs/datasets/`; the folder names are at the top of each script. One entry per policy; each checks the data before training.

```bash
bash scripts/training/train_drawer50_baseline.sh act                # fetching from a drawer
bash scripts/training/train_drawer_edge50_act.sh --experiment=50k  # drawer edge
bash scripts/training/train_drawer_edge50_dp.sh
bash scripts/training/train_drawer_edge50_smolvla.sh
```

## Files

| | |
|---|---|
| `src/drawer_edge_pipeline/trim_dataset.py` | cuts the still frames at both ends of a demonstration |
| `src/drawer_edge_pipeline/splits.py` | splits by whole demonstrations |
| `src/drawer_edge_pipeline/evaluate_*.py` | offline action error for the three policies |
| `scripts/training/` | training entries |
| `scripts/diagnostics/` | camera alignment page, timing of real runs |
| `results/` | records of model choice, tests and real runs |
| `tests/` | software tests |

## Third party

[LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0) · [smolvla_base](https://huggingface.co/lerobot/smolvla_base) (Apache-2.0) · [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0)
