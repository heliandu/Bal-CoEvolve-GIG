# Bal-CoEvolve-GIG, UCOT-SSL, JS-OT & Single-Space Decoupled HMI-OT+EGA-KL: 1%-Labeled Radar Intra-Pulse Modulation Semi-Supervised Recognition

> **最新主线方案 `hmi_decoupled`（单空间并行解耦 HMI-OT + 对等锚定 EGA-KL）**：统一 `w0_sup_warmup` 起点下采用单空间并行解耦训练架构（推理期完全剥离训练投影头，`extra_infer_params = 0`、`replay_max_prob_diff = 0.0`），40-Epoch 未见直达波测试集 EMA **`79.45%`** / Student **`79.41%`**（验证集 **`79.51%`**），`Macro-F1 = 79.30%`，高/中信噪比 **`94.40%` / `94.44%`**，低信噪比（`≤ -8 dB`）**`61.48%`**，极低信噪比（`≤ -10 dB`）**`54.01%`**，完整 **M0 (`58.80%`) → M1 (`72.77%`) → M2 (`77.02%`) → M3 (`79.45%`)** 渐进消融代码位于 [`hmi_decoupled/`](./hmi_decoupled/)，审计结果位于 [`results/hmi_decoupled_40ep/`](./results/hmi_decoupled_40ep/)。详见 **[README_HMI_DECOUPLED.md](./README_HMI_DECOUPLED.md)**。
>
> **分支 `js-ot`**：双模块精简架构 **JS-OT Co-Evolution**（零额外推理参数 `extra_infer_params = 0`，40-Epoch 直达波盲测 EMA **`76.24%`** / Student **`76.72%`**，`SFM_hi = 99.83%`，`4FSK_hi = 89.83%`，`AURC = 0.0555`，6 径多径跨信道零样本 **`68.84%`**）独立模块化代码（[`jsot_coevolve/`](./jsot_coevolve/)）、框架图与方法说明（[`docs/JS-OT_方法说明.md`](./docs/JS-OT_方法说明.md)）及完整审计结果（[`results/jsot_coevolve_v3_40ep/`](./results/jsot_coevolve_v3_40ep/)）。详见 **[README_JS_OT.md](./README_JS_OT.md)**。
>
> 仓库同时包含零额外参数 **UCOT-SSL**（[`ucot_ssl/`](./ucot_ssl/)，详见 **[README_UCOT_SSL.md](./README_UCOT_SSL.md)**）与 **Bal-CoEvolve-GIG**（[`bal_coevolve_gig/`](./bal_coevolve_gig/)）。

本仓库同时包含 **Bal-CoEvolve-GIG** 方法的独立完整代码（已适配 **Google Colab Pro / Linux** 与 **Windows GPU** 双平台）、5 组 50-Epoch 标准消融主程序、Colab Pro 一键启动笔记本，以及最新 50-Epoch 消融实验结果与审计记录。

> **说明**：大型数据与权重文件（`Signal_train.mat`、`Signal_val.mat`、`Metadata_*.npz`、`split_1pct.npz`、`initialization.pt`）受 GitHub 单文件体积限制已通过 `.gitignore` 排除，不纳入版本库。

---

## 一、仓库目录结构

```text
Bal-CoEvolve-GIG/
├── bal_coevolve_gig/
│   ├── models/
│   │   ├── blocks.py                              # IQ/TFI 残差卷积与方向性可变形 STFT 模块
│   │   ├── backbone.py                            # 双视图 IQ+TFI 主干、差分注意力融合与 ThreeHeadModel
│   │   └── gig.py                                 # InnerFusedGNN 内层图网络、64-D 投影头与 EMA 工具
│   ├── data.py                                    # 1% 严格隔离数据读取、批次构造、增强与 CUDA 工具
│   ├── metrics.py                                 # 分 SNR 精度、P2/P4 混淆、Macro-F1、NLL、ECE、AURC
│   ├── engine.py                                  # TG-POG / B-CPL / FP-OLC 训练步、评估与伪标签审计
│   ├── experiment.py                              # 5 组 50-epoch (1% 标注) 消融主程序（支持断点续训与 Drive 同步）
│   └── remote.py                                  # 可选远程 GPU 服务器部署与结果拉取脚本
├── notebooks/
│   └── Bal_CoEvolve_GIG_Ablation_50ep_ColabPro.ipynb   # Google Colab Pro 一键启动笔记本
├── results/
│   └── ablation_50ep/                             # 最新 50-epoch 核心消融结果（CSV / JSON / 训练历史 / 重载回放审计）
├── docs/
│   └── Bal-CoEvolve-GIG_方法设计与实验说明.html     # 离线独立渲染的方法设计与实验说明报告
├── .gitignore
└── README.md
```

---

## 二、核心方法概览

在 **1% 极低目标域标注（1,122 L / 111,078 U，每类仅 66 条）** 与宽信噪比（`-16 ~ +4 dB`）条件下，Bal-CoEvolve-GIG 在纯融合特征空间 `fused [B, 192, 80]` 上以 Mean Teacher（$\eta_{\text{ema}} = 0.97$）为双视图进化底座，并挂载内层图网络 `InnerFusedGNN` 与 3 个轻量模块：

1. **TG-POG（模块 1）**：纯真标融合锚点队列 $Q_L$（$17 \times 16 = 272$，零伪标漂移）+ 内层拓扑熵权威门控 $r_u^{\text{topo}} \in [0.25, 0.90]$（真标恒为 `1.0`）+ 语义亲和纯化外层图（Top-24）。
2. **B-CPL（模块 2）**：1 步残差图扩散 + 扩散稳定度软加权 + 在线分布对齐（DA，$\rho=0.5$）+ 类自适应阈值（CPL，$\tau_c \in [0.78, 0.92]$）+ 跨视图 64-D SupCon 度量对齐。
3. **FP-OLC（模块 3）**：覆盖 100% 无标脉冲（含极低 SNR 未过置信度阈值样本）的外层连边重构一致性 KL。

推理阶段仅保留单脉冲归纳支路，完全移除外层图、锚点队列 $Q_L$ 与度量投影头。

---

## 三、最新实验结果（50 Epochs，1% 标注，37,400 条验证脉冲，均通过 bit-exact 重载审计）

| 实验组（50 Epochs） | 总体 EMA 精度 | $\Delta$ vs Full | `>-6 dB` | `≤ -6 dB` | `≤ -8 dB` (低) | `≤ -10 dB` (极低) | `≥ 0 dB` (高) | Macro-F1 | NLL ↓ | ECE ↓ | 审计状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full`（完整 Bal-CoEvolve-GIG）** | **77.14%** | — | 93.61% | **63.41%** | **57.55%** | **49.61%** | 93.75% | 77.18% | 0.8925 | 0.1029 | PASS (`diff=0.0`) |
| **`wo_tg_pog`（去模块 1：TG-POG）** | 76.01% | **-1.13 pp** | 91.93% | 62.74% | 56.90% | 48.86% | 91.62% | 75.97% | **0.8429** | **0.0900** | PASS (`diff=0.0`) |
| **`wo_b_cpl`（去模块 2：B-CPL）** | 76.66% | **-0.48 pp** | **94.39%** | 61.89% | 55.59% | 47.12% | **94.58%** | **77.54%** | 1.0206 | 0.1346 | PASS (`diff=0.0`) |

---

## 四、快速运行说明

### 1. 数据准备（按以下相对路径放置）
```text
datasets/radar17_direct_m16_p4_v1/
  ├── manifest.json
  ├── Signal_train.mat
  ├── Signal_val.mat
  ├── Metadata_train.npz
  └── Metadata_val.npz
radar17_direct_1pct_s2_s3_20261128/
  ├── split_1pct.npz
  └── initialization.pt
```

### 2. 命令行运行（Linux / Colab Pro / Windows 通用）
```bash
export PROJECT_ROOT=$(pwd)
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 1) 预检（约 30-60 秒，校验 SHA、初始化对齐、梯度与显存）
python -u bal_coevolve_gig/experiment.py --mode preflight --arms all --passes 50

# 2) 运行全部 5 组消融（或通过 --arms 指定任意子集，例如 wo_fp_olc,wo_inner_gnn）
python -u bal_coevolve_gig/experiment.py --mode train --arms all --passes 50
```

在 **Google Colab Pro** 上可直接打开 `notebooks/Bal_CoEvolve_GIG_Ablation_50ep_ColabPro.ipynb`（选择 `A100` 或 `L4` GPU + 高 RAM），并支持每 epoch 自动同步至 Google Drive 实现断点续训。
