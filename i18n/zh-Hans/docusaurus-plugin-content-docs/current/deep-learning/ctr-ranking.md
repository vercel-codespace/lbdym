---
sidebar_position: 2
---

# CTR 预估与特征交叉排序

当召回阶段将百万级物品压缩至几百个候选后，**精排（Fine Ranking）**阶段会利用丰富的用户、物品与上下文特征，精准预测具体交互概率——例如点击率（**CTR**）、转化率（**CVR**）或期望观看时长。

## 为什么特征交叉至关重要

推荐系统的表格数据主要由高基数稀疏类别特征构成（如 `user_id`、`item_id`、`category`、`city`、`hour_of_day`）。单一特征的区分能力有限，真正的强信号往往藏在**特征组合（交叉）**中——例如 `device=mobile AND hour=22 AND category=short_video`。

## 排序模型演进脉络

### 1. 逻辑回归（LR）与人工交叉

稀疏 One-Hot 特征上的线性模型推理快、可解释性强，但需要大量繁琐的人工构造交叉特征，且无法泛化到训练集中从未共同出现过的特征组合。

### 2. 因子分解机（FM）

FM 为每个特征 `i` 学习一个稠密隐向量 `v_i ∈ R^k`，从而自动建模所有二阶特征交互：

```text
y_hat = w_0 + Σ_i w_i · x_i + Σ_i Σ_{j > i} dot(v_i, v_j) · x_i · x_j
```

即使某两个特征从未在训练样本中同时出现，也能通过各自的隐向量内积估计交互强度；且经代数变形后计算复杂度从 `O(k · n^2)` 降至 **`O(k · n)`**。

### 3. Wide & Deep

由 Google Play 提出，联合训练两个分支：

- **Wide（记忆能力）**：基于原始特征与人工交叉特征的线性模型，擅长记忆高频特定规则。
- **Deep（泛化能力）**：Embedding 层 + MLP，擅长泛化到未见过的特征组合。

```text
p(click | x) = σ( W_wide^T [x, cross(x)] + W_deep^T a^(L) + b )
```

### 4. DeepFM

**DeepFM** 用 **FM 层**替换了需要人工工程的 Wide 部分，并且 FM 与 Deep 分支**共享同一套底层特征 Embedding**。这样既省去了手工构造交叉特征，又能端到端同时学习二阶与高阶非线性交互。

### 5. Deep & Cross Network（DCN / DCN-v2）

普通 MLP 其实很难高效拟合乘法类显式交叉（如 `x_1 · x_2 · x_3`）。**DCN** 在 Deep 分支之外并行引入显式 **Cross Layer**：

```text
x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
```

每增加一层 Cross Layer，多项式交互阶数严格提升 1 阶，以极低参数量实现有界高阶显式特征交叉。

## 模型对比

| 模型 | 记忆 / 低阶交互 | 高阶交互 | 是否需要手工特征交叉 |
| --- | --- | --- | --- |
| **LR** | 线性 + 手工交叉 | 无 | 是 |
| **FM** | 自动二阶交互 | 无 | 否 |
| **Wide & Deep** | Wide 线性 + 交叉 | 隐式（MLP） | 是（Wide 侧） |
| **DeepFM** | 自动二阶交互（FM） | 隐式（MLP） | 否 |
| **DCN-v2** | 显式有界高阶交叉 | 隐式（MLP）+ 显式 | 否 |

## 多任务学习（MMoE 与 PLE）

真实业务极少只优化单一 CTR（否则标题党会拉高点击但伤害留存）。现代精排模型常使用 **MMoE（Multi-gate Mixture-of-Experts）** 或 **PLE（Progressive Layered Extraction）** 同时预测 `pCTR`、`pCVR`、`pLike`、`E[WatchTime]` 等多个目标，在共享表征的同时缓解目标冲突导致的负迁移。最终排序通常按业务融合公式打分：

```text
final_score = pCTR^α · (1 + β · E[WatchTime]) · (1 + γ · pLike)
```

## 参考文献

- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *IEEE ICDM 2010*.
- Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792). *DLRS @ RecSys 2016*.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247). *IJCAI 2017*.
- Wang, R., Fu, B., Fu, G., & Wang, M. (2017). [Deep & Cross Network for Ad Click Predictions (DCN)](https://arxiv.org/abs/1708.05123). *ADKDD 2017*.
- Wang, R., Shivanna, R., Cheng, D. Z., et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). *WWW 2021*.
- Ma, J., Zhao, Z., Yi, X., et al. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE)](https://doi.org/10.1145/3219819.3220007). *KDD 2018*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
