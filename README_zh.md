# SO-101 Imitation

[English](README.md) | 中文 | [日本語](README_ja.md)

![抽屉取物的示范](media/preview.webp)

用 SO-101 机械臂做模仿学习的完整流程：采集示范数据、清洗数据、训练三种策略、离线评估和真机测试。基于 [LeRobot](https://github.com/huggingface/lerobot) 0.6.1。网页版：[acerola-ovo.github.io/SO-101-Imitation/](https://acerola-ovo.github.io/SO-101-Imitation/)（中文、英文、日文）。

## 抽屉取物

目标任务由五个连续动作组成：夹住抽屉边缘 → 打开抽屉 → 取出小盒 → 关上抽屉 → 放到指定位置。每条 18～25 秒，是三个任务中最长、最难的一个。

在真机上录制了 50 条示范数据，并用 ACT 训练了第一版模型，共 10,000 步。上图是其中一条示范，由人操作主臂录制。策略的输入是顶部和手腕两台相机的图像，以及关节角度。

## 由易到难的三个任务

| 任务 | 日期 | 示范 | 总时长 | 数据集 |
|---|:---:|:---:|:---:|---|
| 小盒搬运 | 2026-09-07 | 20 条 | 4.8 分钟 | [so101_glue_transfer_return_20ep_v1](https://huggingface.co/datasets/Acerola0v0/so101_glue_transfer_return_20ep_v1) |
| 抽屉边缘夹取 | 2026-09-30 | 50 条 | 12.9 分钟，清洗后 9.1 分钟 | [la-chouti-uncleaned](https://huggingface.co/datasets/Acerola0v0/la-chouti-uncleaned)、[la-chouti-cleaned](https://huggingface.co/datasets/Acerola0v0/la-chouti-cleaned) |
| **抽屉取物** | 2026-09-28 | 50 条 | 18.2 分钟 | 未公开 |

## 真机结果：抽屉边缘夹取

抽屉取物的第一个动作：接近抽屉边缘，夹住，松开，返回起始位置。使用 ACT 策略，2026 年 10 月 16 日测试，每次最长 20 秒。

| 启动次数 | 完成 | 首次夹取成功 | 重试一次后成功 | 重新录制 | 平均录像时长 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 36 | 30 | 25 | 5 | 6 | 12.8 秒 |

是否成功由操作者判断。重新录制的 6 次里有任务失败的情况，原因没有完整记录，所以这组数字不能当作正式的成功率。逐条记录见 [`results/act_robot_runs.csv`](results/act_robot_runs.csv)，录像见 [so101-eval-v1](https://huggingface.co/datasets/Acerola0v0/so101-eval-v1)。

## 三种策略

使用抽屉边缘夹取的 50 条示范：40 条训练，5 条验证，5 条测试，划分见 [`results/split.json`](results/split.json)。

| 策略 | 训练步数 | 选中的模型 | 测试集动作误差 | 误差的计算方式 |
|---|:---:|:---:|:---:|---|
| ACT | 50,000 | 第 45,000 步 | 0.254 | 标准化后的 L1 |
| Diffusion Policy | 50,000 | 第 50,000 步 | 0.030 | 按动作范围归一化的 MAE，前 8 步 |
| SmolVLA | 20,000 | 第 15,000 步 | 0.052 | 按动作范围归一化的 MAE，50 步 |

三种误差的计算方式不同，不能互相比较。

## 运行测试

检查数据清洗、划分和评估程序，不需要机械臂和显卡。Linux，Python 3.12。

```bash
pip install -r requirements-test.txt
python scripts/run_tests.py
```

## 训练

需要 Linux 和 NVIDIA 显卡。数据集放在 `outputs/datasets/`，目录名见各脚本开头。每种策略一个入口，先检查数据再训练。

```bash
bash scripts/training/train_drawer50_baseline.sh act                # 抽屉取物
bash scripts/training/train_drawer_edge50_act.sh --experiment=50k  # 抽屉边缘夹取
bash scripts/training/train_drawer_edge50_dp.sh
bash scripts/training/train_drawer_edge50_smolvla.sh
```

## 目录

| | |
|---|---|
| `src/drawer_edge_pipeline/trim_dataset.py` | 裁剪示范首尾的静止帧 |
| `src/drawer_edge_pipeline/splits.py` | 按整条示范划分训练、验证和测试 |
| `src/drawer_edge_pipeline/evaluate_*.py` | 三种策略的离线动作评估 |
| `scripts/training/` | 训练入口 |
| `scripts/diagnostics/` | 相机对齐网页、真机执行的分段计时 |
| `results/` | 模型选择、测试和真机的原始记录 |
| `tests/` | 软件测试 |

## 第三方

[LeRobot](https://github.com/huggingface/lerobot)（Apache-2.0）· [smolvla_base](https://huggingface.co/lerobot/smolvla_base)（Apache-2.0）· [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100)（Apache-2.0）
