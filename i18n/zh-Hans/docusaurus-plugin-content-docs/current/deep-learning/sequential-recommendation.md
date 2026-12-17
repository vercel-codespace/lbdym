---
sidebar_position: 3
---

# 序列推荐模型

用户兴趣是**动态且多峰**的：同一个用户早上可能在挑耳机，晚上则在逛跑鞋。**序列推荐模型**将用户近期历史交互建模为有序序列 `[i_1, i_2, ..., i_T]`，而非无序的物品集合。

## 目标注意力：DIN（Deep Interest Network）

传统池化（Sum/Mean Pooling）会把用户所有历史物品向量平均成同一个固定长度向量，这会稀释多样兴趣：如果用户近期看过笔记本电脑、吉他和咖啡豆，直接平均三者在评估候选商品“咖啡磨豆机”时会引入大量无关噪声。

**DIN** 引入了以候选物品 `v_target` 为条件的**局部激活机制（Target Attention）**：

```text
u(v_target) = Σ_{j=1..T} a(e_j, v_target) · e_j
```

- 历史中与 `v_target` 相关的物品会获得较高的注意力权重 `a(e_j, v_target)`。
- 无关历史物品的权重接近于零。
- 特别地，DIN **不强制注意力权重之和为 1**（不做 Softmax 归一化），从而保留兴趣强度信息（点击过 10 个咖啡物品的用户，其激活强度显著高于只点击过 1 个的用户）。

**DIEN（Deep Interest Evolution Network）** 在 DIN 基础上加入带注意力更新门的 GRU（AUGRU），进一步刻画兴趣随时间演化的动态轨迹。

## 自注意力架构：SASRec 与 BERT4Rec

受 NLP 中 Transformer 启发，自注意力模型能够捕捉用户交互序列中的长程依赖：

- **SASRec（Self-Attentive Sequential Recommendation）**：采用单向因果（左到右）Transformer 模块，根据 `[i_1, ..., i_t]` 预测下一个物品 `i_{t+1}`，训练高效，兼顾召回与序列表征提取。
- **BERT4Rec**：采用双向自注意力配合掩码物品预测（完形填空式目标），在训练时充分利用上下文双向信息。

## 超长行为序列建模（SIM / TWIN）

在短视频、电商等高频场景下，活跃用户历史行为可达数千甚至数万条，在线直接做全序列注意力会严重超时。**基于检索的兴趣模型（SIM）** 采用两阶段方案：

1. **通用搜索单元（GSU）**：先从超长历史（如最近 10,000 条）中快速检索出与候选物品最相关的 Top 50–100 条记录（按类目硬匹配或向量相似度软检索）。
2. **精确搜索单元（ESU）**：仅对检索出的子序列运行完整目标注意力（如 DIN）。

## 序列模型工程实践建议

- **位置与时间间隔编码**：同时注入相对位置与时间差特征（如 `log(t_now - t_j)`），让模型区分“2 分钟前的点击”与“2 周前的点击”。
- **行为类型 Embedding**：在同一序列中区分点击、购买、收藏、跳过和负反馈等不同动作类型。
- **严防特征穿越（Leakage）**：构造训练序列时必须严格截断，仅使用发生时间**早于**当前目标样本时间戳的历史行为。

## 参考文献

- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
- Zhou, G., Mou, N., Fan, Y., et al. (2019). [Deep Interest Evolution Network for Click-Through Rate Prediction (DIEN)](https://arxiv.org/abs/1809.03672). *AAAI 2019*.
- Kang, W.-C., & McAuley, J. (2018). [Self-Attentive Sequential Recommendation (SASRec)](https://arxiv.org/abs/1808.09781). *IEEE ICDM 2018*.
- Sun, F., Liu, J., Wu, J., et al. (2019). [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690). *CIKM 2019*.
- Pi, Q., Zhou, G., Zhang, Y., et al. (2020). [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction (SIM)](https://arxiv.org/abs/2006.05639). *CIKM 2020*.
