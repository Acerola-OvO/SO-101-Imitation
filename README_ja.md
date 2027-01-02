# SO-101 Imitation

[English](README.md) | [中文](README_zh.md) | 日本語

![引き出しから取り出す実演](media/preview.webp)

SO-101アームによる模倣学習の全工程である。実演の収集、データの整形、三つの方策の学習、オフライン評価、実機での実行を含む。[LeRobot](https://github.com/huggingface/lerobot) 0.6.1に基づく。ウェブページ：[acerola-ovo.github.io/SO-101-Imitation/](https://acerola-ovo.github.io/SO-101-Imitation/)（英語、中国語、日本語）。

## 引き出しからの取り出し

目標とするタスクは、連続する五つの動作からなる。引き出しの縁をつかむ → 引き出しを開ける → 小箱を取り出す → 引き出しを閉める → 指定の位置に置く。1本18～25秒で、三つのタスクの中で最も長く、最も難しい。

実機で50本の実演を記録し、最初のACTモデルを10,000ステップ学習した。上の図はその実演の一つで、人がリーダーアームを操作して記録した。方策の入力は、上部と手首の2台のカメラ画像と関節の状態である。

## 易しい順に並べた三つのタスク

| タスク | 日付 | 実演 | 合計時間 | データセット |
|---|:---:|:---:|:---:|---|
| 小箱の運搬 | 2026-09-07 | 20本 | 4.8分 | [so101_glue_transfer_return_20ep_v1](https://huggingface.co/datasets/Acerola0v0/so101_glue_transfer_return_20ep_v1) |
| 引き出しの縁の把持 | 2026-09-30 | 50本 | 12.9分、整形後9.1分 | [la-chouti-uncleaned](https://huggingface.co/datasets/Acerola0v0/la-chouti-uncleaned)、[la-chouti-cleaned](https://huggingface.co/datasets/Acerola0v0/la-chouti-cleaned) |
| **引き出しからの取り出し** | 2026-09-28 | 50本 | 18.2分 | 非公開 |

## 実機の結果：引き出しの縁の把持

引き出しからの取り出しの最初の動作である。引き出しの縁に近づき、つかみ、放して開始位置に戻る。ACT方策、2026年10月16日、1回の上限は20秒。

| 起動 | 完了 | 1回目で成功 | 1回の再試行後に成功 | 録り直し | 平均録画時間 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 36 | 30 | 25 | 5 | 6 | 12.8 s |

成功したかどうかは操作者が判定した。録り直しの6回にはタスクの失敗が含まれ、理由を完全には記録していないため、この数字は正式な成功率ではない。各回の記録は[`results/act_robot_runs.csv`](results/act_robot_runs.csv)、録画は[so101-eval-v1](https://huggingface.co/datasets/Acerola0v0/so101-eval-v1)にある。

## 三つの方策

引き出しの縁をつかむ50本の実演を用いる。学習用40本、検証用5本、テスト用5本で、分割は[`results/split.json`](results/split.json)に示す。

| 方策 | 学習ステップ数 | 選んだモデル | テストデータでの動作誤差 | 誤差の計算方法 |
|---|:---:|:---:|:---:|---|
| ACT | 50,000 | 45,000ステップ目 | 0.254 | 標準化後のL1 |
| Diffusion Policy | 50,000 | 50,000ステップ目 | 0.030 | 動作範囲で正規化したMAE、最初の8ステップ |
| SmolVLA | 20,000 | 15,000ステップ目 | 0.052 | 動作範囲で正規化したMAE、50ステップ |

三つの誤差は計算方法が異なるため、互いに比較できない。

## テストの実行

データの整形、分割、評価のプログラムを検査する。アームとGPUは不要である。Linux、Python 3.12。

```bash
pip install -r requirements-test.txt
python scripts/run_tests.py
```

## 学習

LinuxとNVIDIAのGPUが必要である。データセットは`outputs/datasets/`に置き、フォルダ名は各スクリプトの冒頭に示す。方策ごとに一つの入口があり、データを検査してから学習する。

```bash
bash scripts/training/train_drawer50_baseline.sh act                # 引き出しからの取り出し
bash scripts/training/train_drawer_edge50_act.sh --experiment=50k  # 引き出しの縁の把持
bash scripts/training/train_drawer_edge50_dp.sh
bash scripts/training/train_drawer_edge50_smolvla.sh
```

## 構成

| | |
|---|---|
| `src/drawer_edge_pipeline/trim_dataset.py` | 実演の前後の静止フレームを除く |
| `src/drawer_edge_pipeline/splits.py` | 実演単位で学習用、検証用、テスト用に分ける |
| `src/drawer_edge_pipeline/evaluate_*.py` | 三つの方策のオフライン動作評価 |
| `scripts/training/` | 学習の入口 |
| `scripts/diagnostics/` | カメラの位置合わせのページ、実機実行の区間ごとの時間計測 |
| `results/` | モデル選択、テスト、実機実行の記録 |
| `tests/` | ソフトウェアのテスト |

## 第三者のモデルとコード

[LeRobot](https://github.com/huggingface/lerobot)（Apache-2.0）· [smolvla_base](https://huggingface.co/lerobot/smolvla_base)（Apache-2.0）· [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100)（Apache-2.0）
