# 不确定性代价半松弛单向最优传输半监督学习（UCOT-SSL）方法说明

> 版本说明：本文档为针对原方案 [不确定性与动态有向流形图协同半监督学习_方法说明.md](file:///E:/第三章/不确定性与动态有向流形图协同半监督学习_方法说明.md) 与极简方案 v1（`UUAG-SSL`）经诊断与升级后的**完整最终改进方法（`UCOT-SSL`）**，所有公式与实现代码 [experiment.py](file:///E:/第三章/experiments/direct_1pct_ucot_ssl_40ep_v1/experiment.py) 严格一一对应。  
> 核心目标：面向**低标注比例、宽信噪比（如 `-16 dB ~ +4 dB`）雷达调制半监督识别**，在不引入任何额外训练/推理网络参数、不设置硬置信阈值、不使用显式负类排斥与外部在线分布对齐（DA）的前提下，以单一**半松弛不确定性代价单向最优传输规划 $A^{w,\mathrm{OT}}$** 同步解决**“伪标签不可靠”**与**“无标签数据利用不足”**两大核心痛点。

---

## 1. 问题定义与双痛点—模块对应总览

在宽信噪比少标注雷达信号识别中，半监督学习面临三重耦合困境：
1. **标签真值与特征质量解耦**：低信噪比有标签脉冲的标签完全正确，但其特征被噪声严重污染；高信噪比无标签脉冲特征清晰，却无真标签保护。
2. **伪标签不可靠与枢纽漂移**：单点分类头在低 SNR 下易产生过自信误判；传统无约束行 Softmax 锚点图易出现热点枢纽锚点（hubness）与难类（如 `P2`）被吞噬；若在无标签节点间建立多跳传播边，则会引发低 SNR 噪声误差回流。
3. **无标签数据利用不足与误排两难**：硬阈值筛选会直接丢弃大量中低 SNR 无标签信号；而强行施加显式负类排斥在极低 SNR 下会产生严重的真类误排。

为一次性解决上述问题，本方法提出以**同一传输规划 $A^{w,\mathrm{OT}}$** 贯穿的三个紧耦合模块：

| 解决的核心痛点 | 提出模块 | 核心机制 | 作用机理 |
|---|---|---|---|
| **伪标签不可靠**（源头提纯与纠偏） | **不确定性容量半松弛单向 OT 锚点图（UCOT Anchor Graph）** | 全量真标签单向动量锚点库（$\mathcal V_l\to\mathcal V_u$）+ 类内不确定性加权/类间 $1/C$ 守恒锚点容量边际 $c_a$ + 滑窗半松弛 Sinkhorn | 阻断无标签误差回流；绕开均匀 Sinkhorn 锚点代价抵消陷阱，压低低 SNR 脏锚点容量；同步抑制热点枢纽并内生均衡类别质量（无需外部 DA） |
| **伪标签不可靠**（监督侧校准与过滤） | **共识门控双层软语义校准模块（$\mathcal L_{\mathrm{sem}}$）** | 统一融合软目标 $\tilde q_i$ 驱动全样本有界二次校准（`L_mse`）+ 连续纯度共识权重 $w_{\mathrm{sem},i}$ 驱动的软交叉熵（`L_soft_ce`） | `L_mse` 以有界梯度在全 SNR 区间提供防过自信分布校准；`L_soft_ce` 仅在图纯度高且“教师—OT 图”一致处锐化决策边界，无硬阈值 |
| **无标签数据利用不足**（全量安全利用） | **全量无标签 OT 锚点关系摊销蒸馏模块（$\mathcal L_{\mathrm{rel}}$）** + 语义侧零丢弃软利用 | **100% 无标签样本**对齐教师去枢纽稀疏传输耦合 $A^{w,\mathrm{OT}}$ 与学生强扰动全锚点余弦分布 $A^s$ | 极低 SNR 样本虽在语义锐化侧自动退让，仍 100% 通过锚点流形几何不变性与隐式远锚软压制贡献表示学习；将 OT 去枢纽几何摊销蒸馏进主干，实现**零推理开销** |

---

## 2. 输入增强与干净 BN 隔离的原生单头师生架构

设有标签训练集为 $\mathcal D_l=\{(x_l,y_l)\}_{l=1}^{N_l}$，无标签训练集为 $\mathcal D_u=\{x_u\}_{u=1}^{N_u}$，调制类别数为 $C$。每个训练步采样 $B_l$ 条有标签脉冲与 $B_u$ 条无标签脉冲，记合并批次大小为 $N_{\mathrm{all}}=B_l+B_u$。

### 2.1 双视图信号增强
对当前合并批次 $x_{\mathrm{all}}=[x_l;\,x_u]$ 分别采样两次独立的弱增强视图：
$$
x_{\mathrm{all}}^{(t)}=[x_l^{(t)};\,x_u^{(t)}]=a_w(x_{\mathrm{all}}), \qquad
x_{\mathrm{all}}^{(s,\mathrm{weak})}=[x_l^{(s)};\,x_u^{(s,\mathrm{weak})}]=a_w'(x_{\mathrm{all}}).
$$
仅对无标签弱视图叠加与信号均方根（RMS）成比例的额外高斯噪声，并执行逐样本能量归一化与去直流均值（记作 $\operatorname{Norm}(\cdot)$），构造无标签强扰动视图 $x_u^s$：
$$
x_{u,i}^s=\operatorname{Norm}\!\left(
x_{u,i}^{(s,\mathrm{weak})}+\sigma_{\mathrm{extra}}\cdot\operatorname{RMS}\!\left(x_{u,i}^{(s,\mathrm{weak})}\right)\cdot\varepsilon_i
\right),\qquad \varepsilon_i\sim\mathcal N(\mathbf 0,\mathbf I).
$$
学生网络输入拼装为 $x_{\mathrm{all}}^s=[x_l^{(s)};\,x_u^s]$；真实标签 $y_l$ 不输入任何神经网络，仅用于监督损失与真标签锚点库。

### 2.2 原生单头双视主干与归一化预测不确定性
在线学生网络 $f_\theta$ 与指数滑动平均（EMA）教师网络 $f_{\bar\theta}$ 具有完全同构的原生单头双视（IQ 时域分支 + STFT 时频图分支 $\to$ 差分注意力融合 $\to$ 单分类头）架构，参数集独立、**不引入任何额外投影头、辅助分类头或图神经网络参数**。对任意输入 $x$，网络输出融合表示 $h(x)\in\mathbb R^d$、$L_2$ 归一化特征 $\bar z(x)$、分类 logits $\ell(x)\in\mathbb R^C$、Softmax 类别概率 $p(x)$ 及有界归一化预测熵不确定性 $u(x)$：
$$
\bar z(x)=\frac{h(x)}{\|h(x)\|_2+\varepsilon}, \qquad
p(x)=\operatorname{Softmax}(\ell(x)), \qquad
u(x)=-\frac{1}{\log C}\sum_{c=1}^{C}p_c(x)\log p_c(x)\in[0,1].
$$
在宽信噪比信号数据中，$u(x)$ 作为主要由低信噪比偶然噪声（aleatoric noise）主导的平滑质量代理，取值天然有界且无需引入 EDL 二阶先验拖累。

### 2.3 教师独立干净 BN 统计隔离
教师网络 $f_{\bar\theta}$ 在停止梯度（$\operatorname{sg}$）下仅接收干净弱视图 $x_{\mathrm{all}}^{(t)}$，并在训练态（`train()`）下独立维护干净信号的 BatchNorm 统计量；每个有效优化步结束后，仅对可学习网络权重执行 EMA 更新：
$$
\bar\theta \leftarrow m_{\mathrm{ema}}\bar\theta + (1-m_{\mathrm{ema}})\theta,
$$
不将学生侧受强高斯噪声污染的 BN 缓冲复制到教师侧，避免推理期分布偏移。教师输出记为：
$$
(\bar z_l^w, p_l^w, u_l^w),\quad (\bar z_u^w, p_u^w, u_u^w) = \operatorname{sg}\!\left(f_{\bar\theta}(x_{\mathrm{all}}^{(t)})\right).
$$

---

## 3. 全量真标签动量锚点库与滑动无标签查询窗口

为彻底消除小批次构图（$B_l$ 接近 $C$）导致的结构性缺类，并保证最优传输边际估计的统计稳定性，训练期维护两项无参缓存：

1. **全量真标签动量锚点库 $\mathcal M_L=\{(\bar z_a, y_a, u_a)\}_{a=1}^{N_l}$**：
   - 训练前用初始教师 $f_{\bar\theta}$ 扫描全部 $N_l$ 条真标签样本完成初始化。
   - 每步完成图传输求解后，仅用当前批次真标签样本的教师弱视图特征与不确定性动量更新对应条目（$a\in\mathcal I_l$）：
     $$
     \bar z_a \leftarrow \frac{m_b\bar z_a+(1-m_b)\bar z_a^w}{\|m_b\bar z_a+(1-m_b)\bar z_a^w\|_2}, \qquad
     u_a \leftarrow \operatorname{clip}\!\left(m_b u_a+(1-m_b)u_a^w,\,0,\,1\right).
     $$
   - 无标签样本**永远只查询、不写入 $\mathcal M_L$**，严格锁定信息流向为 1 跳单向 $\mathcal V_l\to\mathcal V_u$。

2. **轻量级无标签特征先进先出队列 $\mathcal Q_u$**：
   - 仅缓存最近 $M_q$ 条无标签弱视图归一化特征 $\bar z_u^w$（不缓存预测标签，也不建立无标签间传播边），与当前批次 $B_u$ 条无标签特征拼接形成长度为 $M=B_u+M_q$ 的查询窗口矩阵 $Z_q\in\mathbb R^{M\times d}$。
   - 该窗口仅用于降低单批次 Sinkhorn 列边际估计方差，使窗口内平均每类包含充足脉冲以稳定求解对偶势。

---

## 4. 不确定性容量约束的半松弛单向最优传输锚点图（UCOT）

### 4.1 理论洞察：均匀边际 Sinkhorn 下的锚点代价抵消现象
设查询窗口与锚点库间的余弦相似度矩阵为 $S_{ia}=(\bar z_i^w)^\top\bar z_a$（$i\in\{1,\dots,M\},\ a\in\{1,\dots,N_l\}$）。若直观地在标准均匀边际熵正则最优传输中向代价矩阵加入仅依赖锚点的不确定性惩罚 $C_{ia}=(1-S_{ia})+\alpha u_a$，则 Gibbs 核变为 $K_{ia}=\exp(S_{ia}/T_g)\cdot\exp(-\alpha u_a/T_g)$。在精确双边际 Sinkhorn 求解 $P_{ia}=u_i K_{ia} v_a$ 中，仅依赖列索引 $a$ 的因子 $\exp(-\alpha u_a/T_g)$ 会被列缩放对偶变量 $v_a$ **精确吸收抵消**，导致最优传输方案 $P^*$ 对 $u_a$ 完全不变。

### 4.2 类内不确定性加权、类间守恒的锚点先验容量边际
为从根本上破解上述抵消现象，同时解耦锚点的**标签真值**与**特征信噪质量**，本方法不再将 $u_a$ 放入均匀边际的代价矩阵，而是直接将其编码为**锚点先验容量边际分布 $\mathbf c\in\Delta^{N_l-1}$**：
$$
c_a = \frac{1}{C}\cdot
\frac{\exp(-\alpha u_a)}{\sum_{b:\,y_b=y_a}\exp(-\alpha u_b)},
\qquad a=1,\dots,N_l,
$$
其中 $\alpha>0$ 控制高不确定性脏锚点的容量衰减速率。该构造严格满足两条几何与统计不变性：
- **类内去噪**：同一类别内，高 SNR、低不确定性锚点获得远高于低 SNR 噪声锚点的传输容量配额，且即使在紧缩边际下也不被对偶缩放抵消；
- **类间守恒**：对任意类别 $c\in\{1,\dots,C\}$，均有 $\sum_{a:\,y_a=c} c_a = \frac{1}{C}$，保证全部类别在流形图上具备均衡的总发射容量。

### 4.3 半松弛熵正则最优传输与对数域 Sinkhorn 求解
记查询窗口均匀行边际为 $\mathbf r=\frac{1}{M}\mathbf 1_M$。为在抑制热点枢纽锚点与防止难类坍缩的同时，保留对无标签批次类别先验波动的弹性容忍度，在 $\mathbf r$ 与 $\mathbf c$ 之间求解**半松弛熵正则最优传输（Semi-Relaxed Entropic OT）**问题：
$$
\min_{P\ge 0,\; P\mathbf 1_{N_l}=\mathbf r}
\;\langle P,\,\mathbf 1 - S\rangle
+ T_g\,\operatorname{KL}\!\left(P\,\|\,\mathbf r\mathbf c^\top\right)
+ \lambda_{\mathrm{col}}\,\operatorname{KL}\!\left(P^\top\mathbf 1_M\,\|\,\mathbf c\right),
$$
其中 $T_g>0$ 为熵正则温度，$\lambda_{\mathrm{col}}>0$ 为列边际松弛惩罚权重。令半松弛阻尼系数为
$$
\rho_{\mathrm{ot}}=\frac{\lambda_{\mathrm{col}}}{\lambda_{\mathrm{col}}+T_g}\in[0,1],
$$
由一阶 KKT 最优性条件，最优耦合具有形式 $P_{ia}=u_i K_{ia} c_a v_a$（$\log K_{ia}=S_{ia}/T_g$），并可在对数域以 $K_{\mathrm{ot}}$ 步闭式迭代高效求解（初始化 $\log v^{(0)}=\mathbf 0$）：
$$
\log u_i^{(t)} = -\log M - \operatorname{logsumexp}_{a=1}^{N_l}\!\left(\log K_{ia}+\log v_a^{(t-1)}+\log c_a\right),
$$
$$
\log v_a^{(t)} = -\rho_{\mathrm{ot}}\,\operatorname{logsumexp}_{i=1}^{M}\!\left(\log K_{ia}+\log u_i^{(t)}\right),
\qquad t=1,\dots,K_{\mathrm{ot}}.
$$
注：当 $\rho_{\mathrm{ot}}=0$ 时，$\log v_a\equiv 0$，方法平滑退化为按先验容量 $c_a$ 加权的常规行 Softmax 锚点图；当 $\rho_{\mathrm{ot}}\to 1$ 时逼近严格列边际均衡 OT；取 $0<\rho_{\mathrm{ot}}<1$ 可在枢纽抑制、内生类平衡与批次先验波动弹性之间取得最优折中。

### 4.4 Top-$k_l$ 稀疏重归一与图语义输出
仅截取当前无标签批次（前 $B_u$ 行）的对偶修正耦合对数得分：
$$
\widetilde L_{ia}=\log K_{ia}+\log v_a^{(K_{\mathrm{ot}})}+\log c_a, \qquad i=1,\dots,B_u.
$$
对每条无标签脉冲保留得分最高的 $k_l$ 个锚点 $\mathcal N_i=\operatorname{TopK}_a(\widetilde L_{i\cdot}, k_l)$ 并做局部 Softmax 归一化，得到稀疏单向传输邻接分布 $A^{w,\mathrm{OT}}$、内生均衡的图类别分布 $q_i^{G,\mathrm{OT}}$ 及邻域纯度 $\pi_i$：
$$
A_{ia}^{w,\mathrm{OT}}=
\begin{cases}
\displaystyle\frac{\exp(\widetilde L_{ia})}{\sum_{b\in\mathcal N_i}\exp(\widetilde L_{ib})}, & a\in\mathcal N_i,\\
0, & a\notin\mathcal N_i,
\end{cases}
\qquad
q_i^{G,\mathrm{OT}}=\sum_{a\in\mathcal N_i}A_{ia}^{w,\mathrm{OT}}\mathbf y_a,
\qquad
\pi_i=\max_{c\in\{1,\dots,C\}} q_{i,c}^{G,\mathrm{OT}}.
$$
整个 UCOT 求解过程完全处于停止梯度（$\operatorname{sg}$）之下，且**彻底移除外部在线分布对齐（DA）**。

---

## 5. 有标签监督与共识门控双层软语义校准

### 5.1 有标签监督损失
学生网络对有标签批次的预测 $p_l^s$ 直接与真实标签 $y_l$ 计算交叉熵，并按合并批大小归一化：
$$
\mathcal L_{\mathrm{sup}}
=\frac{1}{B_l+B_u}\sum_{l=1}^{B_l}
\left(-\sum_{c=1}^{C} y_{l,c}\log p_{l,c}^s\right).
$$

### 5.2 统一内生平衡软目标与连续共识纯度门控
将 EMA 教师弱视图预测 $p_{u,i}^w$ 与 UCOT 图类分布 $q_i^{G,\mathrm{OT}}$ 线性融合并归一化，得到**唯一统一的平衡软目标 $\tilde q_i$**（同时供给下述两项语义损失，消除目标分裂引起的难类漂移）：
$$
\tilde q_i=\operatorname{Norm}\!\left((1-\beta)p_{u,i}^w+\beta q_i^{G,\mathrm{OT}}\right).
$$
不再设置任何离散硬阈值，而是结合图邻域纯度 $\pi_i$ 与“教师预测—OT 图分布”的 $L_1$ 散度构造连续可靠度门控权重：
$$
w_{\mathrm{sem},i}=\operatorname{clip}\!\left(
\pi_i\exp\!\left(-\eta\|p_{u,i}^w-q_i^{G,\mathrm{OT}}\|_1\right),\,0,\,1
\right).
$$

### 5.3 双层软语义校准损失 $\mathcal L_{\mathrm{sem}}$
令 $\omega(e)=\exp\!\left(-5\left(1-\min(e/E_r,1)\right)^2\right)$ 为前 $E_r$ 轮的平滑高斯升温系数。语义监督由职责互补的两层损失构成：

1. **第一层：全样本有界二次一致性校准（Brier / $\mathcal L_{\mathrm{mse}}$）**：
   对合并批次中全部 $B_l+B_u$ 条样本（有标签拟合教师弱预测 $p_l^w$，无标签拟合融合软目标 $\tilde q_i$）施加均方概率一致约束：
   $$
   \mathcal L_{\mathrm{mse}}
   =\lambda_{\mathrm{mse}}\,\omega(e)\,\frac{1}{(B_l+B_u)C}
   \left(
   \sum_{l=1}^{B_l}\|p_l^s-\operatorname{sg}(p_l^w)\|_2^2
   +\sum_{i=1}^{B_u}\|p_{u,i}^s-\operatorname{sg}(\tilde q_i)\|_2^2
   \right).
   $$
   由于二次损失梯度天然有界，当低 SNR 样本的融合软目标 $\tilde q_i$ 呈高熵扁平分布时，该项不会像硬交叉熵那样强推过自信错误预测，而是驱动学生网络在全 SNR 区间输出良好校准的后验概率。

2. **第二层：连续共识加权软交叉熵（$\mathcal L_{\mathrm{soft\text{-}ce}}$）**：
   对无标签强视图预测 $p_{u,i}^s$ 施加 $w_{\mathrm{sem},i}$ 加权的软交叉熵，仅在“邻域纯净且模型—图双视角一致”的高可靠区域强化判别边界锐化，低 SNR 与冲突样本按 $w_{\mathrm{sem},i}$ 连续平滑退让：
   $$
   \mathcal L_{\mathrm{soft\text{-}ce}}
   =\lambda_{\mathrm{soft\text{-}ce}}\,\omega(e)\,\frac{1}{B_l+B_u}\sum_{i=1}^{B_u}
   \operatorname{sg}(w_{\mathrm{sem},i})
   \left(-\sum_{c=1}^{C}\operatorname{sg}(\tilde q_{i,c})\log p_{u,i,c}^s\right).
   $$

合并语义损失为 $\mathcal L_{\mathrm{sem}}=\mathcal L_{\mathrm{mse}}+\mathcal L_{\mathrm{soft\text{-}ce}}$。

---

## 6. 全量无标签 OT 锚点关系摊销蒸馏（$\mathcal L_{\mathrm{rel}}$）

为解决低质量/极低 SNR 无标签样本在语义锐化分支自然降权后的“利用不足”问题，同时彻底规避显式负类排斥带来的高误排风险，本模块让 **100% 无标签样本**直接复用 UCOT 传输规划进行流形几何对齐。

对每条无标签样本的强扰动学生归一化特征 $\bar z_{u,i}^s$，在全部 $N_l$ 条停止梯度真标签锚点 $\operatorname{sg}(\bar Z_L)$ 上计算常规余弦 Softmax 锚点关系分布：
$$
A_{ia}^s=\frac{\exp\!\left((\bar z_{u,i}^s)^\top\operatorname{sg}(\bar z_a)/T_s\right)}{\sum_{b=1}^{N_l}\exp\!\left((\bar z_{u,i}^s)^\top\operatorname{sg}(\bar z_b)/T_s\right)},
\qquad a=1,\dots,N_l.
$$
按相同锚点索引空间将教师侧去枢纽稀疏传输分布 $A_{i\cdot}^{w,\mathrm{OT}}$（非 Top-$k_l$ 锚点位置为 0）作为目标，计算 100% 无标签样本的锚点关系 KL 散度：
$$
\mathcal L_{\mathrm{rel}}
=\lambda_{\mathrm{rel}}\,\omega(e)\,\frac{1}{B_u}\sum_{i=1}^{B_u}
\operatorname{KL}\!\left(\operatorname{sg}(A_{i\cdot}^{w,\mathrm{OT}})\,\|\,A_{i\cdot}^s\right)
=\lambda_{\mathrm{rel}}\,\omega(e)\,\frac{1}{B_u}\sum_{i=1}^{B_u}\sum_{a\in\mathcal N_i}
\operatorname{sg}(A_{ia}^{w,\mathrm{OT}})
\log\frac{\operatorname{sg}(A_{ia}^{w,\mathrm{OT}})}{A_{ia}^s}.
$$

该设计具有三层几何作用：
1. **100% 全量安全利用**：无需任何门控阈值，即便 `-16 dB ~ -10 dB` 脉冲难以确切指派单类伪标签，仍可通过强/弱扰动下的锚点相对距离不变性约束特征学习；
2. **隐式远锚软排斥**：由于 $A_{ia}^s$ 在全库 $N_l$ 个锚点上做 Softmax 归一化，拉近 Top-$k_l$ 近邻锚点概率的同时会自然压低其余 $N_l-k_l$ 个远端锚点的响应，无需危险的显式负类筛选；
3. **去枢纽几何的摊销蒸馏（Amortized Distillation）**：教师侧 $A^{w,\mathrm{OT}}$ 包含 OT 对偶势 $\log v_a$ 与容量边际 $\log c_a$ 的去枢纽平衡校正，而学生侧 $A^s$ 仅为普通余弦相似度分布——对齐二者等同于将无参 Sinkhorn 的去枢纽几何直接蒸馏进学生主干的特征空间，从而在**推理阶段彻底摆脱 Sinkhorn 与锚点库**。

---

## 7. 联合优化目标、梯度路径与关键超参数配置

### 7.1 总目标与梯度流闭合
在线学生网络 $f_\theta$ 的联合优化目标由三项干净损失构成：
$$
\mathcal L(\theta)=\mathcal L_{\mathrm{sup}}+\mathcal L_{\mathrm{sem}}+\mathcal L_{\mathrm{rel}}.
$$
梯度流向严格闭合如下：
- **可反传路径（仅更新在线学生参数 $\theta$）**：$p_l^s$ 经 $\mathcal L_{\mathrm{sup}}$ 与 $\mathcal L_{\mathrm{mse}}$ 回传；$p_u^s$ 经 $\mathcal L_{\mathrm{mse}}$ 与 $\mathcal L_{\mathrm{soft\text{-}ce}}$ 回传；强视图归一化特征 $\bar z_u^s$ 经 $A^s$ 与 $\mathcal L_{\mathrm{rel}}$ 回传。
- **停止梯度路径（$\operatorname{sg}$）**：EMA 教师全部输出、真标签动量锚点库 $\mathcal M_L$、无标签滑窗队列 $\mathcal Q_u$、容量边际 $c_a$、Sinkhorn 对偶势 $\log v_a$、稀疏耦合 $A^{w,\mathrm{OT}}$、图分布 $q^{G,\mathrm{OT}}$、融合目标 $\tilde q_i$ 与连续权重 $w_{\mathrm{sem},i}$ 均停止梯度。

### 7.2 单步训练流程
1. 采样有标签批次 $(x_l,y_l)$ 与无标签批次 $x_u$，构造教师干净弱视图 $x_{\mathrm{all}}^{(t)}$ 与学生输入 $x_{\mathrm{all}}^s=[x_l^{(s)};\,x_u^s]$。
2. 停止梯度下经 EMA 教师（`train()` 独立干净 BN）前向计算 $(\bar z_l^w,p_l^w,u_l^w)$ 与 $(\bar z_u^w,p_u^w,u_u^w)$。
3. 基于当前真标签锚点库 $\mathcal M_L$ 计算类均衡不确定性容量边际 $c_a$，拼接无标签滑窗队列 $\mathcal Q_u$，执行 $K_{\mathrm{ot}}$ 步对数域半松弛 Sinkhorn 与 Top-$k_l$ 稀疏归一，得到 $A^{w,\mathrm{OT}}$、$q^{G,\mathrm{OT}}$ 与 $\pi$。
4. 构造统一融合软目标 $\tilde q$ 与连续共识权重 $w_{\mathrm{sem}}$；随后用当前批次教师输出更新 $\mathcal M_L$ 与 $\mathcal Q_u$。
5. 学生网络前向计算 $p_l^s, p_u^s, \bar z_u^s$，计算 $\mathcal L_{\mathrm{sup}}$、$\mathcal L_{\mathrm{sem}}=\mathcal L_{\mathrm{mse}}+\mathcal L_{\mathrm{soft\text{-}ce}}$ 与 $\mathcal L_{\mathrm{rel}}$。
6. 反向传播更新学生参数 $\theta$（若混合精度梯度有效），随后对教师权重 $\bar\theta$ 执行 EMA 参数更新。

### 7.3 Radar17 1% 标注基准实现超参数表
| 符号 | 含义 | 默认取值 |
|---|---|---|
| $B_l,\, B_u$ | 有标签/无标签批大小 | $31,\ 97$（$N_{\mathrm{all}}=128$） |
| $N_l,\, M_q$ | 全量锚点库大小 / 无标签滑窗队列长度 | $1{,}122\ (66/\text{类}),\ 415\ (M=512)$ |
| $m_{\mathrm{ema}},\, m_b$ | 教师 EMA 系数 / 锚点库动量系数 | $0.97,\ 0.50$ |
| $\sigma_{\mathrm{extra}},\, E_r$ | 学生强视图额外噪声强度 / 高斯升温轮数 | $0.50,\ 5$ 轮 |
| $T_g,\, \alpha,\, \rho_{\mathrm{ot}}$ | OT 熵正则温度 / 锚点不确定性衰减 / 半松弛系数 | $0.10,\ 2.50,\ 0.75$ |
| $K_{\mathrm{ot}},\, k_l,\, T_s$ | Sinkhorn 迭代步数 / 稀疏 Top-$k_l$ / 学生关系温度 | $6,\ 32,\ 0.15$ |
| $\beta,\, \eta$ | 图分布融合系数 / 共识衰减系数 | $0.45,\ 2.50$ |
| $\lambda_{\mathrm{mse}},\, \lambda_{\mathrm{soft\text{-}ce}},\, \lambda_{\mathrm{rel}}$ | 二次校准 / 软交叉熵 / 锚点关系损失权重 | $50.0,\ 0.50,\ 0.25$ |

---

## 8. 推理阶段（零额外参数与零图计算开销）

推理阶段仅保留训练完成的最终 EMA 平滑单头双视主干网络 $f_{\bar\theta}$，完全移除真标签锚点库 $\mathcal M_L$、无标签滑窗队列 $\mathcal Q_u$、半松弛 Sinkhorn 求解器及全部训练辅助分支：
$$
x \longrightarrow f_{\bar\theta}(x) \longrightarrow p(x)=\operatorname{Softmax}(\ell_{\bar\theta}(x)), \qquad
\hat c(x)=\arg\max_{c\in\{1,\dots,C\}} p_c(x).
$$
相比原始监督单头主干，推理阶段参数量与计算量增量均为 **0**。

---

## 9. 核心实验验证摘要（Radar17 1% 标注，40 轮，37,400 验证集）

在严格零泄漏（`u_labels_read=False`、`snr_used_in_fit=False`、`test_opened=False`）与 Bit-Exact 重载回放审计通过（`pred_exact=True`、`max_prob_diff=0.0`，见 [audit.json](file:///E:/第三章/experiments/direct_1pct_ucot_ssl_40ep_v1/results/ucot_ssl/audit.json)）的协议下，`UCOT-SSL` 取得以下结果（完整对照见 [实验报告](file:///E:/第三章/不确定性与动态有向流形图协同半监督学习_文献评估与实验报告_20261203.md)）：
- **总体精度（末轮 EMA）**：**`75.37%`**（Student `75.84%`，高 SNR `91.34%`，低 SNR `56.44%`，极低 SNR `48.81%`，Macro-F1 `75.17%`），在全部零额外参数单头方案中排名第一；较原方法复现 `edl_dag_faithful`（`64.67%`）提升 **`+10.70 pp`**（低 SNR `+16.02 pp`），较方案 A v1 `uuag_ssl`（`73.71%`）提升 **`+1.66 pp`** 且从 `-16 dB` 到 `+4 dB` 全 11 档 SNR 无一倒退，较 `s3_mt_knn_cbst`（`73.80%`）提升 **`+1.57 pp`**（低 SNR `+5.11 pp`）。
- **全系列最优概率校准与零漂移**：**`NLL = 0.8268`**、**`ECE = 0.0740`**、**`AURC = 0.0595`**（全部优于双头+InnerGNN 基线 `bal_coevolve_gig` 的 `0.9328 / 0.1136`）；在完全无外部 DA 的前提下，高 SNR 难类 `P2` 从 `uuag_ssl` 的 `162/600 (to_other=366)` 恢复至 **`543/600 (to_other=0)`**。
- **机制审计与待补验证**：Ep 0/10/20/40 四次离线 `ot_audit` 均证实 UCOT 图严格优于传统行 Softmax 图并将类预测标准差压缩 `21%–24%`；后续待补 `ρ_ot=0`、`α=0`、`λ_rel=0` 三组端到端消融以及多划分/冻结测试集确认，以完成论文最终因果闭环。

---

## 附录：用于绘制论文框架图的一段话精简描述（UCOT-SSL）

本方法采用教师—学生协同的原生单头双视（IQ 与 STFT 时频图差分注意力融合）半监督学习框架，在不引入任何额外训练或推理参数、不设置硬置信阈值且无需外部在线分布对齐（DA）的前提下，由双视图信号增强、不确定性容量半松弛单向最优传输锚点图（UCOT）以及双层软语义与全量锚点关系联合监督三部分构成。具体而言，每个训练步对有标签批次 $(x_l, y_l)$ 与无标签批次 $x_u$ 构造弱增强视图，将干净弱视图送入独立维护干净 BN 统计的停止梯度 EMA 教师网络 $f_{\bar\theta}$（真实标签 $y_l$ 不输入网络，仅用于监督损失与锚点库），同时将有标签弱视图与叠加额外高斯噪声的无标签强视图 $x_u^s$ 送入可反传的在线学生网络 $f_\theta$，输出 $L_2$ 归一化融合特征 $\bar z$、Softmax 类别概率 $p$ 与有界归一化预测熵不确定性 $u(x)=-\sum_c p_c\log p_c/\log C$。在仅训练期挂载的 UCOT 图模块中，方法维护全量真实标注样本的动量锚点库 $\mathcal M_L=\{(\bar z_a, y_a, u_a)\}$（仅由教师有标签弱输出与真标签更新，永不被无标签样本覆写）以及轻量级无标签弱特征滑动窗口队列 $\mathcal Q_u$，并将锚点不确定性编码为类内去噪、类间总质量严格守恒为 $1/C$ 的先验容量边际 $c_a=\frac{1}{C}\exp(-\alpha u_a)/\sum_{b:y_b=y_a}\exp(-\alpha u_b)$（避免均匀 Sinkhorn 下锚点代价被列对偶势抵消）；随后在滑动无标签查询窗口与全量真标签锚点库之间执行对数域半松弛 Sinkhorn 最优传输与当前批次行级 Top-$k_l$ 稀疏重归一，一步得到去枢纽且内生类均衡的单向传输耦合 $A^{w,\mathrm{OT}}$、图类别分布 $q^{G,\mathrm{OT}}=\sum_a A_{ia}^{w,\mathrm{OT}}\mathbf y_a$ 及邻域纯度 $\pi_i=\max_c q_{i,c}^{G,\mathrm{OT}}$。在联合监督阶段，在线学生网络仅由三项损失共同优化：一是有标签预测 $p_l^s$ 与真实标签 $y_l$ 的监督交叉熵 $\mathcal L_{\mathrm{sup}}$；二是共识门控双层软语义校准损失 $\mathcal L_{\mathrm{sem}}$，先将教师弱预测 $p_{u,i}^w$ 与 OT 图分布融合为统一内生平衡软目标 $\tilde q_i=\operatorname{Norm}((1-\beta)p_{u,i}^w+\beta q_i^{G,\mathrm{OT}})$，以全样本有界二次一致性 $\mathcal L_{\mathrm{mse}}$（拟合 $\operatorname{sg}([p_l^w,\tilde q_u])$）实现全信噪比防过自信校准，并叠加由连续纯度共识权重 $w_{\mathrm{sem},i}=\pi_i\exp(-\eta\|p_{u,i}^w-q_i^{G,\mathrm{OT}}\|_1)$ 加权的软交叉熵 $\mathcal L_{\mathrm{soft\text{-}ce}}$，使高可靠一致样本主导边界锐化而低质冲突样本平滑退让；三是面向 100% 无标签样本（含全部极低信噪比信号）的锚点传输关系摊销蒸馏损失 $\mathcal L_{\mathrm{rel}}=\operatorname{KL}(\operatorname{sg}(A_{i\cdot}^{w,\mathrm{OT}})\,\|\,A_{i\cdot}^s)$，将教师去枢纽 Top-$k_l$ 传输耦合按锚点 ID 对齐至学生强视图在全锚点库 $\operatorname{sg}(\bar Z_L)$ 上的普通余弦 Softmax 分布 $A^s$，在无需显式负类排斥的前提下通过几何流形不变性与隐式远锚软压制安全利用全部低质无标签信号，并将去枢纽几何直接蒸馏进学生特征空间。所有教师输出、锚点库、滑窗队列、Sinkhorn 对偶势、图输出与软权重均停止梯度，总损失 $\mathcal L=\mathcal L_{\mathrm{sup}}+\mathcal L_{\mathrm{sem}}+\mathcal L_{\mathrm{rel}}$ 仅反传更新学生参数 $\theta$ 并经 EMA 更新教师权重 $\bar\theta$；推理阶段仅保留最终 EMA 单头双视融合主干 $f_{\bar\theta}$，完全移除锚点库、滑窗队列、最优传输与所有训练辅助分支，相对监督单头主干零额外推理参数与计算开销。
