# Single-Space Decoupled HMI-OT + EGA-KL, JS-OT, UCOT-SSL & Bal-CoEvolve-GIG: Radar Intra-Pulse Modulation Semi-Supervised Recognition

> **最新主线方案 `hmi_decoupled`（单空间并行解耦 HMI-OT + 对等锚定 EGA-KL，1% / 5% / 10% 多标注比例）**：采用单空间并行解耦训练架构（推理期整支剥离训练期附加模块，以 `strict=True` 无损重载回原生单头 `ThreeHeadModel`，`extra_infer_params = 0`、`replay_max_prob_diff = 0.0`），在严格嵌套的 **1% (`1,122`) / 5% (`5,610`) / 10% (`11,220`)** 有标签预算下，`37,400` 脉冲未见测试集总体精度（EMA / Student）单调递增达到 **`79.45% / 79.41%`**（1%） → **`82.51% / 82.48%`**（5%） → **`82.53% / 82.52%`**（10%），高信噪比（`0 ~ +4 dB`）达到 **`94.40% → 98.74% → 99.37%`**（10% 下多相码 `P2 / P4` 达 **`600 / 600` 零误分**），`Macro-F1` 达 **`79.30% → 82.39% → 82.48%`**，`ECE` 单调降至 **`0.0527 → 0.0220 → 0.0162`**。完整代码位于 [`hmi_decoupled/`](./hmi_decoupled/)，消融与多比例审计结果分别位于 [`results/hmi_decoupled_40ep/`](./results/hmi_decoupled_40ep/) 与 [`results/hmi_decoupled_ratios_40ep/`](./results/hmi_decoupled_ratios_40ep/)。详见 **[README_HMI_DECOUPLED.md](./README_HMI_DECOUPLED.md)**。
>
> **历史对照分支**：仓库同时保留零额外推理参数 **JS-OT Co-Evolution**（[`jsot_coevolve/`](./jsot_coevolve/)，详见 **[README_JS_OT.md](./README_JS_OT.md)**）、**UCOT-SSL**（[`ucot_ssl/`](./ucot_ssl/)，详见 **[README_UCOT_SSL.md](./README_UCOT_SSL.md)**）与 **Bal-CoEvolve-GIG**（[`bal_coevolve_gig/`](./bal_coevolve_gig/)）。

---

## 一、最新主线方案（`hmi_decoupled`）：1% / 5% / 10% 不同标注率实验结果与准确率曲线

![不同标注比例下的准确率曲线](./docs/figures/label_ratio_accuracy_curves.png)

### 1. 1% / 5% / 10% 未见测试集全指标对比（`37,400` 脉冲，`extra_infer_params = 0`）

| 标注比例 | 阶段 / 方案 | 有标签 / 无标签脉冲数 | Val All (EMA) | Test All (EMA / Stu) | High (`0..+4`) | Mid (`-6..-2`) | Low (`≤ -8`) | VLow (`≤ -10`) | Macro-F1 | 高信噪比 `P2 / P4` (`/600`) | ECE ↓ | NLL ↓ | AURC ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | 有监督热身起点 (`w0_sup_1pct`) | `1,122 / 111,078` | 59.35% | 58.80% | 86.66% | 77.01% | 31.16% | 24.80% | 58.92% | 515 / 428 | 0.0771 | 1.2946 | 0.1593 |
| **1%** | **本文半监督 (`ssl_1pct`)** | `1,122 / 111,078` | 79.51% | **79.45% / 79.41%** | 94.40% | 94.44% | 61.48% | 54.01% | 79.30% | 478 / 552 | 0.0527 | 0.6828 | 0.0464 |
| **5%** | 有监督热身起点 (`w0_sup_5pct`) | `5,610 / 106,590` | 61.90% | 61.77% | 88.56% | 80.17% | 34.66% | 28.07% | 61.63% | 512 / 477 | 0.0486 | 1.1381 | 0.1317 |
| **5%** | **本文半监督 (`scheme_a_5pct`)** | `5,610 / 106,590` | 82.59% | **82.51% / 82.48%** | 98.74% | 97.74% | **63.64%** | **55.92%** | 82.39% | 573 / 597 | 0.0220 | 0.5381 | 0.0249 |
| **10%** | 有监督热身起点 (`w0_sup_10pct`) | `11,220 / 100,980` | 65.95% | 65.78% | 93.11% | 85.79% | 37.36% | 29.59% | 65.84% | 483 / 546 | 0.0524 | 1.0307 | 0.0977 |
| **10%** | **本文半监督 (`scheme_a_10pct_probed_swa`)** | `11,220 / 100,980` | **82.63%** | **82.53% / 82.52%** | **99.37%** | **98.75%** | 62.70% | 54.52% | **82.48%** | **600 / 600** | **0.0162** | **0.5323** | **0.0234** |

### 2. 1% 标注统一起点（`w0_sup_warmup`）40-Epoch 渐进消融（`M0 → M1 → M2 → M3`）

| 阶段 | 配置说明 | Test All (EMA / Stu) | High (`0..+4`) | Mid (`-6..-2`) | Low (`≤ -8`) | VLow (`≤ -10`) | Macro-F1 | ECE ↓ | NLL ↓ | AURC ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0** | 1% 有监督热身起点 (`w0_sup_warmup`) | 58.80% | 86.66% | 77.01% | 31.16% | 25.02% | 58.92% | 0.0771 | 1.3852 | 0.1593 |
| **M1** | 基础师生分类自训练 (`s1_teacher_cls`) | 72.77% / 73.39% | 89.32% | 91.08% | 51.85% | 43.00% | 73.62% | 0.0866 | 0.9381 | 0.0865 |
| **M2** | `+ 模块 1`：单空间精简 `HMI-OT` (`m2_hmi_only`) | 77.02% / 77.06% | 93.93% | 93.62% | 56.92% | 48.96% | 76.82% | **0.0489** | 0.7357 | 0.0534 |
| **M3** | **`+ 模块 2`：单空间并行解耦 + 对等锚定 `EGA-KL` (`m3_full`)** | **79.45% / 79.41%** | **94.40%** | **94.44%** | **61.48%** | **54.01%** | **79.30%** | 0.0527 | **0.6828** | **0.0464** |

---

## 二、仓库目录结构

```text
Bal-CoEvolve-GIG/
├── hmi_decoupled/                             # 最新主线方案：单空间并行解耦 HMI-OT + EGA-KL (1% / 5% / 10%)
│   ├── config.py                              # 1% / 5% / 10% 嵌套划分协议与超参配置
│   ├── models/                                # 原生 ThreeHeadModel 骨干与训练期双输出头
│   ├── data.py                                # 划分严格隔离读取、SHA256 校验与雷达波形增强
│   ├── metrics.py                             # 分 SNR 精度、Macro-F1、NLL、ECE、AURC 与配对 McNemar
│   ├── hmi_ot_decoupled.py                    # 模块 1 (精简 HMI-OT) 与模块 2 (O(N_l D) 对等锚定 EGA-KL)
│   ├── experiment.py                          # 1% (M3 / M2) 40-Epoch 渐进消融训练与逐比特回放审计
│   ├── eval_test.py                           # 1% 未见测试集零参数膨胀评测
│   ├── experiment_ratios.py                   # 5% / 10% 有监督热身与方案 A 40-Epoch 半监督训练
│   ├── continue_10pct_probed.py               # 10% 类内条件探针可靠性加权续训与轨迹权重平滑 (SWA)
│   ├── eval_test_ratios.py                    # 1% / 5% / 10% 未见测试集统一零参数膨胀评测
│   └── plot_label_ratios.py                   # 不同标注比例准确率对比曲线复现脚本
├── jsot_coevolve/                             # 历史方案：JS-OT Co-Evolution
├── ucot_ssl/                                  # 历史方案：UCOT-SSL
├── bal_coevolve_gig/                          # 历史方案：Bal-CoEvolve-GIG
├── docs/
│   ├── figures/
│   │   ├── label_ratio_accuracy_curves.png    # 1% / 5% / 10% 总体与逐信噪比准确率曲线 (PNG)
│   │   ├── label_ratio_accuracy_curves.pdf    # 1% / 5% / 10% 总体与逐信噪比准确率曲线 (矢量 PDF)
│   │   └── jsot_framework.png
│   ├── JS-OT_方法说明.md
│   ├── UCOT-SSL_方法说明.md
│   └── Bal-CoEvolve-GIG_方法设计与实验说明.html
├── results/
│   ├── hmi_decoupled_40ep/                    # 1% M0 → M1 → M2 → M3 40-Epoch 渐进消融审计与测试集结果
│   ├── hmi_decoupled_ratios_40ep/             # 1% / 5% / 10% 嵌套划分、训练轨迹、回放审计与测试集完整数据
│   ├── jsot_coevolve_v3_40ep/
│   ├── ucot_ssl_40ep/
│   └── ablation_50ep/
├── notebooks/
│   └── Bal_CoEvolve_GIG_Ablation_50ep_ColabPro.ipynb
├── README_HMI_DECOUPLED.md                    # 最新主线方案详细文档与运行指南
├── README_JS_OT.md
├── README_UCOT_SSL.md
├── .gitignore
└── README.md
```

> **说明**：大型数据与权重文件（`Signal_*.mat`、`Metadata_*.npz`、`split_*.npz`、`*.pt`）受 GitHub 单文件体积限制已通过 `.gitignore` 排除，所有实验的 SHA256 绑定协议、逐轮训练轨迹、逐比特回放审计记录（`audit.json`）及未见测试集评估数据（`test_eval_*.json`、`per_snr_*.csv`）均完整收录于 `results/` 目录。

---

## 三、快速运行指南（`hmi_decoupled`）

```bash
export PROJECT_ROOT=$(pwd)
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 1) 1% 渐进消融 (M3 / M2) 预检、训练与测试集评估
python -u hmi_decoupled/experiment.py --mode preflight --arms m3_full,m2_hmi_only
python -u hmi_decoupled/experiment.py --mode train --arms m3_full,m2_hmi_only --passes 40 --stop-epoch 40
python -u hmi_decoupled/eval_test.py

# 2) 5% 与 10% 标注比例训练及 10% 类内条件探针可靠性加权续训
python -u hmi_decoupled/experiment_ratios.py --mode train --ratios 5pct,10pct --passes 40
python -u hmi_decoupled/continue_10pct_probed.py --stage s1 --mode train
python -u hmi_decoupled/continue_10pct_probed.py --stage s2 --mode train
python -u hmi_decoupled/continue_10pct_probed.py --stage s3 --mode train
python -u hmi_decoupled/continue_10pct_probed.py --stage swa --mode audit

# 3) 1% / 5% / 10% 未见测试集统一评估与准确率曲线绘制
python -u hmi_decoupled/eval_test_ratios.py
python -u hmi_decoupled/plot_label_ratios.py
```

---

## 四、历史方案参考（`Bal-CoEvolve-GIG` 50-Epoch 1% 验证集消融）

| 实验组（50 Epochs） | 总体 EMA 精度 | $\Delta$ vs Full | `>-6 dB` | `≤ -6 dB` | `≤ -8 dB` (低) | `≤ -10 dB` (极低) | `≥ 0 dB` (高) | Macro-F1 | NLL ↓ | ECE ↓ | 审计状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full`（完整 Bal-CoEvolve-GIG）** | **77.14%** | — | 93.61% | **63.41%** | **57.55%** | **49.61%** | 93.75% | 77.18% | 0.8925 | 0.1029 | PASS (`diff=0.0`) |
| **`wo_tg_pog`（去模块 1：TG-POG）** | 76.01% | **-1.13 pp** | 91.93% | 62.74% | 56.90% | 48.86% | 91.62% | 75.97% | **0.8429** | **0.0900** | PASS (`diff=0.0`) |
| **`wo_b_cpl`（去模块 2：B-CPL）** | 76.66% | **-0.48 pp** | **94.39%** | 61.89% | 55.59% | 47.12% | **94.58%** | **77.54%** | 1.0206 | 0.1346 | PASS (`diff=0.0`) |
