# 单空间并行解耦 HMI-OT + EGA-KL (`hmi_decoupled`): 雷达脉内调制 1% 半监督识别

本目录提供统一 `w0_sup_warmup`（20 轮 1% 三分支有监督热身，`initialization_w0.pt`，SHA256 `fca71d0da296de3ba60b4476e8b85757d8e5b823cd0d954d43a4709068727e5f`）起点下 **单空间并行解耦 HMI-OT + EGA-KL（`hmi_decoupled`）** 的独立模块化实现，以及 **M0 → M1 → M2 → M3** 完整 40-Epoch 渐进消融与未见测试集审计结果。

- **单空间并行解耦与零推理参数膨胀**：主干编码器输出共享特征 $\mathbf{h}_{80}$ 后并行分为分类支路（$\mathbf{h}_{80} \to \text{FusionProjector} \to \text{Classifier}$，推理期保留）与训练期残差关系度量支路（$\mathbf{h}_{80} \to \mathbf{z} = \mathbf{h}_{80} + g_{\text{proj}}(\mathbf{h}_{80})$，仅维护唯一 80 维锚点表）。推理阶段整支剥离训练期附加模块，以 `strict=True` 无损重载回原生单头 `ThreeHeadModel`（`extra_infer_params = 0`、`replay_max_prob_diff = 0.0`）。

---

## 一、目录结构

```text
hmi_decoupled/
├── __init__.py
├── config.py                # w0_sup_warmup 起点协议与 M3 / M2 40-Epoch 超参配置
├── models/                  # 原生 ThreeHeadModel 骨干与训练期双输出头定义
├── data.py                  # 1% 划分严格隔离读取、SHA256 校验与雷达波形增强
├── metrics.py               # 分 SNR 精度、逐类召回、P2/P4 混淆、Macro-F1、NLL、ECE、AURC 与配对 McNemar
├── hmi_ot_decoupled.py      # 模块 1 (单空间精简 HMI-OT) 与模块 2 (对等锚定 EGA-KL) 及数学单元测试
├── experiment.py            # 40-Epoch 预检、训练 (m3_full / m2_hmi_only) 与原生单头逐比特回放审计
└── eval_test.py             # 37,400 脉冲未见测试集零参数膨胀评测与配对统计

results/hmi_decoupled_40ep/
├── final_m3_m2_ablation_report.md   # M0 → M1 → M2 → M3 未见测试集渐进消融与对照汇总报告
├── test_eval_m3_m2.json             # 37,400 脉冲未见测试集完整指标与配对 McNemar 检验
├── split_audit.json                 # 1% 划分零泄漏审计记录
├── STATUS.json                      # 训练完成状态摘要
├── m3_full/                         # M3 完整方案 40 轮预检、协议、轨迹与回放审计 (PASS, diff=0.0)
└── m2_hmi_only/                     # M2 仅模块 1 消融 40 轮预检、协议、轨迹与回放审计 (PASS, diff=0.0)
```

---

## 二、方法设计

1. **模块 1：基于强噪探针容量与层次边际最优传输的伪标签生成（`HMI-OT`）**  
   对 `1,122` 个真实有标签锚点施加固定强噪扰动（`std = 0.55`）计算预测香农熵 $u_a$，构建类内指数衰减容量先验 $c_{a|y_a} \propto \exp(-\alpha u_a)$，使高稳定性锚点获得更高传输容量并限制易混淆噪声锚点的质量吸纳；在单一解耦超球面空间 $\mathbf{z}$ 上结合窗口边际校准语义似然构建代价核，采用锚点级与类别级双尺度 KL 链式列松弛求解传输矩阵 $\mathbf{Q}_u$ 与类别后验 $\mathbf{q}^*_u$，保证非均匀锚点容量下的全局类别边际均衡；进一步通过教师预测与传输后验的 Jensen-Shannon 共识度融合软分类目标并生成连续样本信任度，提高伪标签生成的质量。

2. **模块 2：单空间并行解耦与对等锚定同侪核心关系对齐（`EGA-KL`）**  
   在共享主干 $\mathbf{h}_{80}$ 上并行接入轻量化残差投影头 $g_{\text{proj}}$，将锚点关系几何约束与线性分类超平面压缩隔离在不同支路，同时使抗噪几何梯度回传至共享主干；在解耦空间 $\mathbf{z}$ 内利用同类锚点同侪余弦中心度构建类核心分布，并依据模态一致性、JSD 共识度与主次类概率间隔 $(q^*_{(1)} - q^*_{(2)})$ 连续门控无标签目标从实例级软邻域分布向类核心分布的过渡；由于解耦投影头不直接接收分类交叉熵梯度，损失函数采用有标签锚定项与无标签对齐项 `0.5 / 0.5` 对等归一化，在保持真标签类原型边界稳定的同时提高无标签信号的利用效率。

---

## 三、统一起点（`w0_sup_warmup`）40-Epoch 未见测试集结果（`37,400` 脉冲）

| 阶段 | 配置说明 | 模块 1 (`HMI-OT`) | 模块 2 (并行解耦 `EGA-KL`) | Test All (EMA / Stu) | High (`0..+4`) | Mid (`-6..-2`) | Low (`≤ -8`) | VLow (`≤ -10`) | Macro-F1 | `2FSK_hi` / `4FSK_hi` / `SFM_hi` / `T2_hi` | ECE ↓ | NLL ↓ | AURC ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0** | 1% 有监督热身起点 (`w0_sup_warmup`) | — | — | 58.80% | 86.66% | 77.01% | 31.16% | 25.02% | 58.92% | 46.5% / 81.3% / 93.7% / 94.5% | 0.0771 | 1.3852 | 0.1593 |
| **M1** | 基础师生分类自训练 (`s1_teacher_cls`) | — | — | 72.77% / 73.39% | 89.32% | 91.08% | 51.85% | 43.00% | 73.62% | 37.2% / 94.8% / 70.2% / 100.0% | 0.0866 | 0.9381 | 0.0865 |
| **M2** | `+ 模块 1`：单空间精简 `HMI-OT` (`m2_hmi_only`) | ✓ | — | 77.02% / 77.06% | 93.93% | 93.62% | 56.92% | 48.96% | 76.82% | 70.3% / 87.2% / **99.8%** / 100.0% | **0.0489** | 0.7357 | 0.0534 |
| **M3** | **`+ 模块 2`：单空间并行解耦 + 对等锚定 `EGA-KL` (`m3_full`)** | ✓ | ✓ | **79.45% / 79.41%** | **94.40%** | **94.44%** | **61.48%** | **54.01%** | **79.30%** | **78.8%** / 86.5% / 99.5% / **100.0%** | 0.0527 | **0.6828** | **0.0464** |

---

## 四、运行命令

```bash
export PROJECT_ROOT=/path/to/workspace
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 1) 数学单元测试与 GPU 预检（校验数据 SHA、剥离零误差与断点确定性）
python -u hmi_decoupled/experiment.py --mode preflight --arms m3_full,m2_hmi_only

# 2) 运行 M3 完整方案 40 轮半监督训练与原生单头回放审计
python -u hmi_decoupled/experiment.py --mode train --arms m3_full --passes 40 --stop-epoch 40

# 3) 运行 M2（仅模块 1）40 轮渐进消融训练与回放审计
python -u hmi_decoupled/experiment.py --mode train --arms m2_hmi_only --passes 40 --stop-epoch 40

# 4) 未见测试集（37,400 脉冲）零参数膨胀评估与配对 McNemar 统计
python -u hmi_decoupled/eval_test.py
```
