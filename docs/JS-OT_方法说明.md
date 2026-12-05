# 基于半松弛最优传输的雷达信号半监督识别方法（JS-OT Co-Evolution）说明

## 一、总体架构

本方法面向极低标注率（1%，每类仅 66 条，共 `1,122` 条有标签样本）与宽信噪比（`-16 ~ +4 dB`）下的 17 类雷达脉内调制半监督识别，整体由两个协同闭环的模块组成：

![JS-OT Co-Evolution 网络框架图](./figures/jsot_framework.png)

- **模块 1（特征–语义联合半松弛 OT 模块）**：首先在无标注滑动窗口内按各类平均预测占比对教师预测概率做有界校正，得到消除类别偏向的预测概率，并按预测熵为全量真实有标签锚点分配类内不等、类间等量的传输容量，使高确定度干净锚点承担主要权重；然后将样本与锚点之间的特征余弦距离和校正后的类别概率合并为联合传输代价并求解半松弛最优传输，使高信噪比信号凭借语义准确区分细粒度调制、低信噪比信号依托特征空间中的真实锚点邻域获得可靠归属；最后基于每条样本权重最高的 Top-$K$ 锚点邻域权重聚合生成软伪标签，并在窗口内按每类配额筛选预测与传输一致的共识样本，提高伪标签生成的质量。
- **模块 2（分类–度量解耦双空间协同进化模块）**：接收模块 1 输出的软伪标签、共识样本与 Top-$K$ 锚点邻域权重，在分类空间通过主分类头与一致性副头解耦施加连续信任度加权软监督与有界均衡一致性约束，兼顾判别力与概率校准；在度量空间通过预训练残差锚定投影，一方面以共识样本执行跨视图对比学习拉开易混调制类间边界，另一方面利用 Top-$K$ 锚点邻域权重对全部无标注样本执行关系蒸馏，将极低信噪比信号同样转化为有效表征梯度。优化后的特征分布反哺模块 1 提升后续传输精度，形成正向闭环；训练期辅助分支与模块 1 在推理阶段完全剥离，在零额外推理开销下提高无标签信号的利用效率。

---

## 二、模块 1：特征–语义联合半松弛最优传输（`jsot_coevolve/js_ot.py`）

### 2.1 全量真实锚点库与熵加权等类容量先验

维护全部 $N_L = 1,122$ 条真实有标签样本的动量特征与归一化预测熵 $\mathcal{M}_L = \{(z_a, y_a, u_a)\}_{a=1}^{N_L}$（动量系数 $m = 0.40$，仅由真实标注批次的教师干净视图更新）。其中预测不确定度由归一化香农熵刻画：

$$u_a = -\frac{1}{\log C}\sum_{c=1}^{C} p_{a,c}\log p_{a,c} \in [0, 1]$$

为使干净锚点承担主要传输权重并保证类间容量均衡，按类内指数衰减、类间总和守恒定义锚点先验容量边际：

$$c_a = \frac{1}{C} \cdot \frac{\exp(-\alpha u_a)}{\sum_{a':\, y_{a'} = y_a}\exp(-\alpha u_{a'})}, \quad \sum_{a:\, y_a = c} c_a = \frac{1}{C}\ (\forall c)$$

其中 $\alpha = 2.50$。

### 2.2 无标注滑动窗口先验有界校正

将当前无标注批次（$B_u = 97$）与近期 FIFO 队列（$415$ 条）拼接为长度 $M = 512$ 的滑动查询窗口 $\{(z_i, p_i)\}_{i=1}^{M}$。在窗口内统计各类平均预测占比 $\bar{p}_c = \frac{1}{M}\sum_{i=1}^{M} p_{i,c}$，执行有界边缘先验校正：

$$r_c = \mathrm{clip}\!\left(\left(\frac{1/C}{\max(\bar{p}_c, 10^{-3})}\right)^{0.60},\, 0.65,\, 1.55\right), \qquad \tilde{p}_{i,c} = \frac{p_{i,c} r_c}{\sum_{k=1}^{C} p_{i,k} r_k}$$

### 2.3 特征–语义联合代价与半松弛 Sinkhorn 求解

将查询样本与真实锚点的特征余弦距离与窗口校正后的语义概率约束融合为联合传输代价矩阵：

$$C_{ia} = \big(1 - \langle z_i, z_a \rangle\big) - \tau_{\mathrm{sem}}\log \max(\tilde{p}_{i, y_a},\, \delta_{\mathrm{sem}})$$

其中 $\tau_{\mathrm{sem}} = 0.05$，$\delta_{\mathrm{sem}} = 0.08$，$T_g = 0.10$。在对数域执行 $6$ 步列松弛半松弛 Sinkhorn 迭代（查询侧质量精确守恒为 $1/M$，锚点侧采用 KL 软约束 $\rho_{\mathrm{ot}} = 0.88$）：

$$\log u_i \leftarrow -\log M - \mathrm{LSE}_a\!\big(\log K_{ia} + \log v_a + \log c_a\big), \qquad \log v_a \leftarrow -\rho_{\mathrm{ot}}\,\mathrm{LSE}_i\!\big(\log K_{ia} + \log u_i\big)$$

随后在传输对数权重 $\log K_{ia} + \log v_a + \log c_a$ 上截取每条样本权重最高的 Top-$K$（$K = 32$）锚点并做行内 Softmax 归一，得到 **Top-$K$ 锚点邻域权重** $A_{i}^{\mathrm{OT}}$（索引集 $\mathcal{N}_K(i)$），再加权聚合真实锚点标签并与校正预测融合生成软伪标签：

$$q_i^{\mathrm{OT}} = \sum_{a \in \mathcal{N}_K(i)} A_{ia}^{\mathrm{OT}} \mathbf{e}_{y_a}, \qquad \tilde{q}_i = \mathrm{Norm}\!\big((1 - \beta)\tilde{p}_i + \beta q_i^{\mathrm{OT}}\big) \quad (\beta = 0.50)$$

### 2.4 窗口内类均衡 Top-$K_c$ 共识筛选

在同一 $M = 512$ 传输窗口内，先选出预测与传输结果一致且置信度达下限（$\max_c \tilde{q}_{i,c} \ge 0.78$）的候选集合 $\mathcal{A} = \{i \mid \arg\max \tilde{p}_i = \arg\max q_i^{\mathrm{OT}} \land \max \tilde{q}_i \ge 0.78\}$，再对每个类别 $c$ 按配额上限 $K_c = \mathrm{round}(\rho_{\mathrm{cls}} M / C)$（$\rho_{\mathrm{cls}}$ 随预热从 $0.25$ 升至 $0.45$）截取置信度最高的 Top-$K_c$ 样本构成类均衡共识掩码，使存在固有概率分流的多相码与强势调制类均能以均衡比例进入度量对比学习。

---

## 三、模块 2：分类–度量解耦双空间协同进化（`jsot_coevolve/engine.py`）

### 3.1 分类空间：训练期双头解耦与连续信任度软监督

在线学生网络在融合特征 $h_{80}^s$ 上挂载双头结构 `FusionLogits`（主分类头 `classifier` 与一致性副头 `consistency`）：
- **有标签监督**：$\mathcal{L}_{\mathrm{sup}}$ 仅在主分类头上对有标签弱视图计算交叉熵；
- **连续信任度软伪监督**：定义连续信任权重 $w_i^{\mathrm{sem}} = \pi_i \exp(-\eta \|\tilde{p}_i - q_i^{\mathrm{OT}}\|_1)$（$\pi_i = \max_c q_{i,c}^{\mathrm{OT}}$，$\eta = 1.50$），在主分类头上对无标签强视图计算加权软交叉熵 $\mathcal{L}_{\mathrm{pl}}$；
- **均衡有界一致性护盾与头耦合**：构造均衡一致性目标 $q_i^{\mathrm{cons}} = \mathrm{Norm}(0.75\tilde{p}_i + 0.25 q_i^{\mathrm{OT}})$，在一致性副头上施加有界 Brier/MSE 一致性 $\mathcal{L}_{\mathrm{cons}}$，并以轻量均方误差 $\mathcal{L}_{\mathrm{match}}$（权重 `0.01`）耦合主副头。

### 3.2 度量空间：残差锚定投影、共识对比与全量锚点关系蒸馏

训练期构建与主干融合特征同维的残差投影头 $z = h_{80} + \mathrm{Proj}(h_{80})$（末层小方差零偏置初始化，保证初期特征平滑演进）：
- **共识跨视图监督对比学习** $\mathcal{L}_{\mathrm{supcon}}$：在有标签样本与模块 1 筛出的窗口类均衡共识无标签样本上，联合学生与教师视图计算跨视图监督对比损失（温度 `0.15`），拉开易混调制类间边界；
- **全量无标注样本锚点关系蒸馏** $\mathcal{L}_{\mathrm{rel}}$：对 100% 无标注强视图样本（含极低信噪比样本）计算学生特征到全量 `1,122` 个真实锚点的温度缩放 Softmax 分布 $A_i^s$（$T_s = 0.15$），在 Top-32 锚点集上最小化 $\mathrm{KL}(\mathrm{sg}(A_i^{\mathrm{OT}}) \parallel A_i^s)$。

### 3.3 正向闭环与零额外开销推理部署

学生参数通过总损失 $\mathcal{L} = \mathcal{L}_{\mathrm{sup}} + \mathcal{L}_{\mathrm{cons}} + \mathcal{L}_{\mathrm{match}} + \mathcal{L}_{\mathrm{pl}} + \mathcal{L}_{\mathrm{supcon}} + \mathcal{L}_{\mathrm{rel}}$ 反向传播更新，并通过参数级 EMA（$\gamma = 0.97$，教师保留独立干净视图 BN 统计）反哺教师网络与模块 1 的联合传输求解。

推理部署时彻底剥离 `FusionLogits.consistency`、`gig_projector` 以及模块 1 的锚点库与滑窗求解器，权重以 `strict=True` 无损重载回原生单头 `ThreeHeadModel`（回放审计验证 `extra_infer_params = 0`、`max_prob_diff = 0.0`）。

---

## 四、实验审计汇总（1% 标注，40 Epochs）

- **验证集（`37,400` 脉冲）**：EMA 总体准确率 **`76.33%`**（Student **`76.76%`**），`High (0..+4 dB) = 93.25%`，`Mid (-6..-2 dB) = 92.50%`，`Low (≤-8 dB) = 56.46%`，`SFM_hi = 99.67%`，`4FSK_hi = 89.67%`，`P2/P4 to_other = 0/0`，`NLL = 0.8933`，`ECE = 0.1023`，`AURC = 0.0568`。第 40 轮全验证集 OT 审计显示 17 类共识入选数高度均衡于 `[1013, 1023]`，共识纯度达 **`95.61%`**。
- **冻结直达波测试集（`37,400` 脉冲）**：EMA **`76.24%`** / Student **`76.72%`**，`SFM_hi = 99.83%`（`599/600`），`4FSK_hi = 89.50%`（Student `89.83%`），`P2/P4 to_other = 0/0`，`AURC = 0.0566`（Student `0.0555`）。
- **跨信道 6 径瑞利衰落多径零样本测试集（`47,600` 脉冲，无重训）**：EMA **`68.56%`** / Student **`68.84%`**，多径低信噪比（`-14..-8 dB`）达 **`49.08%`**，多径高信噪比 `SFM` 达 **`96.86%`**、`4FSK` 达 **`84.36%`**。
