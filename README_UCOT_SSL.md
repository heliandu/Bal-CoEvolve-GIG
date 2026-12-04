# UCOT-SSL: Uncertainty-Cost Semi-Relaxed Unidirectional Optimal Transport for 1%-Labeled Wide-SNR Radar SSL

本分支（`ucot-ssl`）提供 **UCOT-SSL**（不确定性代价半松弛单向最优传输半监督学习）的**完全独立、跨平台可运行（Linux / Colab Pro / Windows）模块化代码**、方法数学说明文档，以及 1% 标注 40-Epoch 完整审计实验结果。

> **核心特点**：**0 额外训练参数、0 额外推理参数**（原生单头 `ThreeHeadModel`，无外挂 GNN / 投影头 / 外部 DA / 硬置信度阈值），仅以 1 个单向半松弛 OT 锚点库 + 3 项连续损失，在 1% 标注（1,122 L / 111,078 U）宽信噪比（`-16 ~ +4 dB`）基准上取得 **`75.37%`** 审计精度、全场最优校准（`NLL = 0.8268, ECE = 0.0740`）与最高 `P2` 保持率（`543/600, to_other = 0`）。

---

## 一、目录结构

```text
ucot_ssl/
├── __init__.py
├── config.py                # 40-Epoch 1% 协议与超参数配置
├── models/
│   ├── __init__.py
│   ├── blocks.py            # IQ/TFI 残差卷积与方向性可变形 STFT 模块
│   └── backbone.py          # 原生单头双视图 IQ+TFI 骨干网络 (ThreeHeadModel)
├── data.py                  # 1% 严格隔离数据加载、SHA 校验、增强与 RNG 工具
├── metrics.py               # 分 SNR 精度、P2/P4 混淆、Macro-F1、NLL、ECE、AURC
├── ot_bank.py               # 核心模块：不确定性容量半松弛单向 OT 锚点库 + 数学单元测试
├── engine.py                # Clean-BN Mean Teacher、3 项损失训练步、预检与精确回放审计
└── experiment.py            # 独立跨平台 CLI 主程序（preflight / train / audit，支持断点续训）

docs/
└── UCOT-SSL_方法说明.md      # 完整方法设计、最优传输推导与实验分析文档

results/ucot_ssl_40ep/
├── summary.json             # 40-Epoch 汇总指标与全基线配对对比
├── per_snr.csv              # 11 档 SNR (-16 ~ +4 dB) 精度与 P2/P4 混淆明细
├── split_audit.json         # 1% 划分零泄漏审计
└── ucot_ssl/
    ├── preflight.json       # 预检与 OT 数学单元测试报告
    ├── protocol.json        # 完整超参数与 SHA 绑定清单
    ├── history.json         # 40 轮逐轮训练/验证曲线与 OT 机制审计
    └── audit.json           # 原生单头 ThreeHeadModel 重载回放审计 (PASS, max_prob_diff=0.0)
```

---

## 二、核心方法摘要

1. **单向不确定性容量半松弛 OT 锚点图（`V_l → V_u`，`ot_bank.py`）**：
   - 维护全部 `1,122` 条真实标注锚点 $(z_a, y_a, u_a)$ 与 `415` 长度无标注滑窗（组成 `M = 512` 稳定查询窗）。
   - 类内不确定度加权容量先验 $c_a = \frac{1}{17}\frac{\exp(-2.5 u_a)}{\sum_{b \in y_a}\exp(-2.5 u_b)}$ 保证每类总容量严格为 $1/17$ 且高 SNR 干净锚点占主导。
   - 6 步对数域半松弛 Sinkhorn（$T_g=0.10, \rho_{\mathrm{ot}}=0.75$）求解均衡传输耦合，Top-32 归一化得稀疏锚点耦合 $A_i^w$ 与平衡图后验 $q_i^G$（一举替代 kNN 图与外部 DA）。
2. **三项零参数连续损失（`engine.py`）**：
   - `L_sup`：标注批监督交叉熵；
   - `L_sem = L_mse + L_soft_ce`：统一融合软目标 $\tilde{q}_i = 0.55\,p_{t,i} + 0.45\,q_i^G$，由有界 Brier/MSE（$\lambda_{\mathrm{mse}}=50$）护住难类与校准，并由连续一致门控 $w_{\mathrm{sem},i}=\pi_i \exp(-2.5\|p_{t,i}-q_i^G\|_1)$ 加权软交叉熵；
   - `L_rel`：100% 无标注样本锚点关系 KL 蒸馏 $\mathrm{KL}(\mathrm{sg}(A_i^w)\|A_i^s)$，全面激活 `-16 ~ -8 dB` 低 SNR 无标注表征。

---

## 三、40-Epoch 审计结果（1% 标注，37,400 验证脉冲）

| 指标 | Overall EMA | High (`≥0 dB`) | Low (`≤-8 dB`) | VLow (`≤-10 dB`) | Macro-F1 | NLL ↓ | ECE ↓ | `P2 / P4` (`to_other`) | 推理额外参数 | 审计状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`ucot_ssl`** | **75.37%** | 91.34% | **56.44%** | **48.81%** | 75.17% | **0.8268** | **0.0740** | **543(`0`)** / 467(`0`) | **0** | `PASS (diff=0.0)` |

---

## 四、快速运行

```bash
export PROJECT_ROOT=/path/to/workspace   # 包含 datasets/radar17_direct_m16_p4_v1 与 split/init 文件
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 1) 预检（含 OT 数学单元测试、B1 初始化校验与梯度检查）
python -u ucot_ssl/experiment.py --mode preflight --passes 40

# 2) 40 轮训练 + 自动原生单头精确回放审计
python -u ucot_ssl/experiment.py --mode train --passes 40
```
