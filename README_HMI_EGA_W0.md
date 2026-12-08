# HMI-OT + EGA-KL (`hmi_ega_w0`): 统一起点下零网络结构改动的雷达脉内调制半监督识别

本分支（`hmi-ega-w0`）提供统一 `w0_sup_warmup`（20 轮 1% 三分支有监督热身，`initialization_w0.pt`）起点下 **HMI-OT + EGA-KL（`hmi_ega_w0`）** 的代码实现与 40-Epoch 完整审计结果（含验证集、未见直达波测试集及配对 McNemar 统计）。

- **网络结构零改动**：训练与推理全程不挂载任何外接 `gig_projector`（`gig_projector_added = False`、`extra_infer_params = 0`），直接在原生 `ThreeHeadModel` 的 `h80`（80 维）与 `f32 = fusion_projector(h80)`（32 维）表征空间上执行半监督训练策略，推理阶段以 `strict=True` 无损重载回原生单头 `ThreeHeadModel`（`max_prob_diff = 0.0`）。

---

## 一、目录结构

```text
hmi_ega_w0/
├── __init__.py
├── config.py                # w0_sup_warmup 与 40-Epoch hmi_ega_w0 协议配置
├── models/                  # 原生 ThreeHeadModel 骨干与训练期 FusionLogits 双输出封装
├── data.py                  # 1% 划分隔离加载、SHA 校验与多信噪比雷达波形增强
├── metrics.py               # 分 SNR 精度、P2/P4 混淆、Macro-F1、NLL、ECE、AURC
├── hmi_ot.py                # 模块 1 (HMI-OT) 与模块 2b (双原生空间 EGA-KL) 实现及数学单元测试
├── experiment.py            # 40-Epoch 预检、训练与原生单头逐比特回放审计主程序
├── eval_test_w0.py          # 未见直达波测试集 (37,400 脉冲) 零参数膨胀评测与配对统计
├── probe_w0_init.py         # initialization_w0.pt 起点零训练伪标签离线验证
└── check_anomalies.py       # 实时训练参数与细粒度类别健康巡检脚本

results/hmi_ega_w0_40ep/
├── ablation_comparison_vs_s4.md   # 同起点未见测试集完整对比汇总表
├── comparison_vs_s4_ep40.json     # 40 轮验证集对比与审计摘要
├── test_eval_vs_s4.json           # 37,400 脉冲未见测试集详细指标与配对 McNemar 检验
├── split_audit.json               # 1% 划分零泄漏审计
├── STATUS.json                    # 训练完成状态记录
└── hmi_ega_w0/
    ├── preflight.json             # 预检、数学单元测试与剥离等价性校验
    ├── protocol.json              # 完整配置与 SHA256 绑定清单
    ├── history.json               # 40 轮训练与验证轨迹
    ├── audit.json                 # 原生 ThreeHeadModel 逐比特回放审计 (PASS, max_prob_diff=0.0)
    └── result_epoch40.json        # 第 40 轮终态汇总
```

---

## 二、核心半监督训练策略

1. **分层边际正则最优传输（`HMI-OT`）**：  
   在全部 `1,122` 个真实有标签锚点上建立锚点级与类别级双尺度 KL 链式列松弛（平方根窗口尺度 $\tau_{\mathrm{cls}}(M)=\tau_{\mathrm{anc}}+\sqrt{M/C}\,T_g$，射影对偶不动点残差判据收敛），结合窗口 Hellinger 边际校准与 $1/C$ 均匀单纯形平滑融合语义概率与几何相似度，并以无参 Jensen-Shannon 度量共识构建软监督目标与样本可靠度权重，提高伪标签生成的质量。

2. **双原生空间锚点收缩（`EGA-KL`）**：  
   在原生 `h80` 与 `f32` 双表征空间共享 `1,122` 锚点参考系，采用同侪余弦中心度加权突出高密度纯净类核，并由“模态一致 $\times$ JSD 共识 $\times$ 主次类概率间隔 $(q_{(1)}^\star - q_{(2)}^\star)$”连续调控各样本从局部传输邻域向主类原型的收缩强度，提高无标签信号的利用效率。

---

## 三、统一起点（`w0_sup_warmup`）40-Epoch 未见测试集结果（`37,400` 脉冲）

| 方案 | 训练期外接投影头 | Test All (EMA / Stu) | High (`0..+4`) | Mid (`-6..-2`) | Low (`≤-8`) | VLow (`≤-10`) | Macro-F1 | `2FSK_hi` / `4FSK_hi` / `SFM_hi` / `T2_hi` | `P2` / `P4` (`to_other`) | ECE ↓ | NLL ↓ | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w0_sup_warmup` | 无 | 58.80% | 86.66% | 77.01% | 31.16% | 25.02% | 58.92% | 46.5% / 81.3% / 93.7% / 94.5% | 515(15) / 428(3) | 0.0771 | 1.3852 | 0.1593 |
| `s1_teacher_cls` | 无 | 72.77% / 73.39% | 89.32% | 91.08% | 51.85% | 43.35% | 73.62% | 37.2% / 94.8% / 70.2% / 100.0% | 473(0) / 567(0) | 0.0866 | 0.9675 | 0.0865 |
| `s2_add_jsot` | 无 | 77.12% / 77.32% | 94.21% | 93.90% | 56.81% | 48.70% | 76.99% | 72.8% / 87.3% / 99.5% / 100.0% | 486(0) / 545(0) | 0.0577 | 0.7535 | 0.0539 |
| `s4_full_jsot` | 有 (`gig_projector`) | 79.26% / 79.24% | 94.71% | 94.55% | 60.82% | 53.10% | 79.17% | 79.5% / 87.7% / 99.7% / 100.0% | 488(0) / 539(0) | 0.0556 | 0.6858 | 0.0425 |
| **`hmi_ega_w0`（本方案）** | **无（纯原生结构）** | **79.25% / 79.23%** | **94.85%** | **94.52%** | **60.74%** | **53.04%** | **79.13%** | **82.3% / 87.2% / 97.8% / 100.0%** | **484(0) / 556(0)** | **0.0431** | **0.6594** | **0.0417** |
