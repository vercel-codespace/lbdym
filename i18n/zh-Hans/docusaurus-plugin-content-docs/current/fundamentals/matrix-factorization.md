---
sidebar_position: 3
---

# 矩阵分解

**矩阵分解（Matrix Factorization, MF）** 将用户和物品同时映射到同一个低维**隐语义空间（Latent Factor Space）**（维度 `k` 通常为 32–256）。相比直接记忆稀疏的共现关系，矩阵分解学习到的稠密向量能够泛化到大量未观察过的“用户—物品”组合。

## 核心公式

给定形状为 `|U| × |I|` 的稀疏交互矩阵 `R`，矩阵分解用用户隐向量 `p_u` 与物品隐向量 `q_i` 的内积近似交互分数，并常加入全局与个体偏置项：

```text
r_hat(u, i) = μ + b_u + b_i + dot(p_u, q_i)
```

- `μ`：全局平均评分或基础交互率。
- `b_u`：用户偏置（刻画习惯打高分或高频点击的用户）。
- `b_i`：物品偏置（刻画普遍受欢迎或高质量的物品）。
- `p_u, q_i ∈ R^k`：学习得到的用户兴趣隐向量与物品属性隐向量。

## 常见训练目标

### 1. 显式反馈（FunkSVD / Biased MF）

针对显式评分数据，在已观测集合 `(u, i) ∈ Ω` 上最小化带 L2 正则的平方误差：

```text
L = Σ_{(u, i) ∈ Ω} (r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)
```

通常使用**随机梯度下降（SGD）**或**交替最小二乘法（ALS）**求解。

### 2. 隐式反馈（加权 ALS）

针对点击、播放、浏览等隐式信号，Hu、Koren 与 Volinsky 提出了基于置信度加权的目标函数：

- 二值偏好：`pref(u, i) = 1`（用户交互过物品 `i`），否则为 `0`。
- 置信度权重：`c(u, i) = 1 + α · count(u, i)`（重复交互次数越多，偏好置信度越高）。

```text
L = Σ_{u, i} c(u, i) · (pref(u, i) - dot(p_u, q_i))^2 + λ · (Σ_u ‖p_u‖^2 + Σ_i ‖q_i‖^2)
```

固定 `Q` 时每个 `p_u` 都有独立的岭回归闭式解（反之亦然），因此 **ALS** 非常易于在海量数据上分布式并行计算。

### 3. 成对排序损失（BPR-MF）

点式（Pointwise）损失更关注评分拟合精度，而非 Top-K 排序质量。**贝叶斯个性化排序（BPR）** 通过采样三元组 `(u, i+, i-)`（`i+` 为正样本，`i-` 为未交互负样本）直接优化相对序关系：

```text
L_BPR = - Σ_{(u, i+, i-)} log( σ( score(u, i+) - score(u, i-) ) ) + λ · ‖Θ‖^2
```

其中 `σ(x) = 1 / (1 + exp(-x))` 为 Sigmoid 函数。

## 极简 SGD 单步更新示例（Python）

```python
import numpy as np


def sgd_step(
    u: int,
    i: int,
    rating: float,
    mu: float,
    bu: np.ndarray,
    bi: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr: float = 0.01,
    reg: float = 0.02,
) -> float:
    pred = mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i]))
    err = rating - pred

    bu[u] += lr * (err - reg * bu[u])
    bi[i] += lr * (err - reg * bi[i])

    p_old = P[u].copy()
    P[u] += lr * (err * Q[i] - reg * P[u])
    Q[i] += lr * (err * p_old - reg * Q[i])
    return err * err
```

## 工程实践要点

- **优势**：应对稀疏数据的能力显著优于邻域 CF；产出的紧凑向量可直接接入近邻检索系统用于线上召回。
- **局限**：纯矩阵分解难以自然融入丰富的侧边特征（上下文、时间、用户画像、物品文本）。**因子分解机（FM）**与**双塔神经网络**正是在矩阵分解思想上扩展出了对任意特征的支持。

## 参考文献

- Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). *IEEE Computer*, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). *IEEE ICDM 2008*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI 2009*.
