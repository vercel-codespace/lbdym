---
sidebar_position: 1
slug: /intro
---

# 推荐算法概述

推荐系统用于在特定上下文中预测哪些物品（商品、文章、视频、音乐或用户关系）与目标用户最相关。现代工业级推荐系统通常不依赖单一的巨型模型，而是采用**多阶段漏斗架构（Multi-Stage Pipeline）**，在百万乃至亿级候选集中平衡相关性、延迟与多样性。

## 多阶段推荐漏斗架构

在线服务通常面临严格的端到端延迟预算（一般为 50–200 ms），不可能用复杂深度网络对全库数百万物品逐一打分。因此，工业界普遍通过多个阶段逐步缩小候选集规模：

```text
全量物品库 (10^6 - 10^8 物品)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. 召回 / Retrieval (10^2 - 10^3)       │  高速候选集生成（CF、双塔 + ANN、规则召回）
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. 粗排 / Coarse Ranking (可选, ~10^2)  │  轻量级模型快速过滤多路召回结果
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. 精排 / Fine Ranking (~10 - 50)       │  强特征交叉/序列模型精准预估（DeepFM、DCN、DIN）
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. 重排 / Re-ranking (最终展示 Top-K)    │  多样性（MMR/DPP）、业务规则、去重、流量调控
└─────────────────────────────────────────┘
```

### 各阶段核心职责

| 阶段 | 核心目标 | 典型候选规模 | 常见算法 |
| --- | --- | --- | --- |
| **召回（Retrieval）** | 在极低延迟下最大化覆盖用户可能感兴趣的物品 | 百万级 → 百/千级 | ItemCF、Swing、矩阵分解、双塔模型 + ANN |
| **粗排（Coarse Ranking）** | 低成本合并与筛选多路召回候选集 | 千级 → 百级 | 逻辑回归、轻量 MLP、蒸馏模型 |
| **精排（Fine Ranking）** | 精准预测具体交互目标（CTR、CVR、观看时长） | 百级 → 十级 | FM、Wide & Deep、DeepFM、DCN、DIN、多任务（MMoE） |
| **重排（Re-ranking）** | 优化整个列表的综合体验，而非单点打分 | 十级 → 最终 Top-K | MMR、DPP、Listwise Transformer、业务约束 |

## 显式反馈与隐式反馈

推荐模型主要从两类用户信号中学习偏好：

- **显式反馈（Explicit Feedback）**：用户直接表达的好恶，如 1–5 星评分、点赞/点踩、文字评价。信号清晰，但数据非常稀疏，因为绝大多数用户很少主动评分。
- **隐式反馈（Implicit Feedback）**：用户的自然行为日志，如点击、浏览、停留时长、加购、购买、划走跳过。数据量极大且贴近真实行为，但存在噪声（未点击不等于不喜欢，点击也可能是误触）。

现代大规模推荐系统主要以**隐式反馈**为主，常通过多任务学习同时建模点击、完播、点赞、转化等多个目标。

## 文档导览

- **端到端直观认知**：[一次推荐请求的完整生命周期](./request-walkthrough)——结合具体数值，追踪单次真实用户请求如何流经所有阶段。
- **基础算法**：[协同过滤](./fundamentals/collaborative-filtering)、[基于内容的推荐](./fundamentals/content-based)与[矩阵分解](./fundamentals/matrix-factorization)。
- **深度学习模型**：[双塔召回模型](./deep-learning/two-tower-retrieval)、[CTR 预估与特征交叉排序](./deep-learning/ctr-ranking)与[序列推荐模型](./deep-learning/sequential-recommendation)。
- **评估与工程实践**：[评估指标体系](./evaluation-and-serving/evaluation-metrics)、[冷启动与重排策略](./evaluation-and-serving/cold-start-and-reranking)、[特征工程与样本构造](./evaluation-and-serving/feature-engineering-and-data)、[在线服务与 ANN 检索](./evaluation-and-serving/serving-architecture-and-ann)与[偏差治理与线上排查手册](./evaluation-and-serving/debugging-and-biases)。
- **实战教程**：[端到端落地实战](./practical-tutorials/end-to-end-implementation)、[电商推荐](./practical-tutorials/ecommerce-recommendation)、[短视频信息流](./practical-tutorials/short-video-feed)、[资讯与社交信息流](./practical-tutorials/news-and-social-feed)与[动手实验：迷你多阶段推荐系统](./practical-tutorials/hands-on-mini-recsys)。
- **术语表**：[推荐系统常用术语释义](./glossary)。
- **参考文献**：[经典论文、教材与开源资料索引](./references)。

## 参考文献

- Ricci, F., Rokach, L., & Shapira, B. (Eds.). *Recommender Systems Handbook*. Springer.
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
