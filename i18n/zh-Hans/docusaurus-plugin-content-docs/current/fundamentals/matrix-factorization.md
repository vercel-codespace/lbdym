---
sidebar_position: 3
---

# 矩阵分解

在[点击记录表](./collaborative-filtering)里，Alice 和 GPS 手表交叉的那一格是空的。怎么给这块手表打分？**矩阵分解（MF）** 从点击规律中学出两张小表。一张给每位用户配一串数字，叫作**向量**。另一张给每件商品配一个同样长度的向量。这些学出来的向量叫作**嵌入向量（Embedding）**。

## 用两个向量算出一个分数

假设 Alice 的向量是 `[2, 1]`。把它与商品向量中相同位置的数字分别相乘，再把结果加起来。这种计算叫作**点积**。

| 商品 | 向量示例 | 给 Alice 的推荐分数 |
| --- | --- | --- |
| 能量胶 | `[3, 0]` | `2 × 3 + 1 × 0 = 6` |
| GPS 手表 | `[0, 3]` | `2 × 0 + 1 × 3 = 3` |

对 Alice 来说，能量胶排第一。换成向量为 `[1, 2]` 的用户，两个分数就会对调，手表排第一。这里的数字是为了演示排序而编的，6 分本身没有固定含义。

## 这些数字从哪儿来？

在**训练**过程中，模型反复调整向量，让打分结果更符合过去的行为。一种做法是鼓励模型把用户点过的商品排在没点过的商品前面。如果 Carol 点了手表，训练就可能改变手表的向量。由于所有人共用同一个手表向量，给 Alice 的推荐分数也可能跟着变。

向量的每个位置对应一个**潜在因子**。它代表从数据里学到的一种规律，未必能用“跑步”这样简单的词来命名。下面公式里的 `k` 是每个向量的因子数。上例中 `k = 2`。

## 公式和训练方法（选读）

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
L = Σ_{(u, i) ∈ Ω} [(r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)]
```

通常使用**随机梯度下降**（SGD）或**交替最小二乘法**（ALS）求解。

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
