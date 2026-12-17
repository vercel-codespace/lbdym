---
sidebar_position: 1
---

# 双塔召回模型

**双塔模型（Two-Tower / Dual Encoder）** 是大规模推荐系统**召回（候选集生成）**阶段的工业标准深度学习架构。它将矩阵分解推广到了深度神经网络，使用两个独立子网络分别编码丰富的用户/上下文特征与物品特征。

## 模型结构

```text
用户与上下文特征                        物品特征
（用户 ID、历史行为、设备、时间）        （物品 ID、类目、文本、创作者）
            │                                       │
            ▼                                       ▼
   ┌─────────────────┐                     ┌─────────────────┐
   │  用户塔 User    │                     │  物品塔 Item    │
   │ (Embedding+MLP) │                     │ (Embedding+MLP) │
   └─────────────────┘                     └─────────────────┘
            │                                       │
            ▼                                       ▼
     用户向量 u ∈ R^d                        物品向量 v ∈ R^d
            └───────────────► dot(u, v) ◄───────────┘
                           （或 cosine / τ）
```

由于双塔**仅在最后一层内积（或余弦相似度）处交互**，系统可以将离线建库与在线服务彻底解耦：

1. **离线阶段**：用物品塔批量计算全库物品向量 `v_i`，写入**近似最近邻（ANN）**向量索引（如 FAISS、ScaNN、HNSW 或 Milvus）。
2. **在线阶段**：收到请求时**仅推理一次用户塔**生成向量 `u`，再通过 ANN 索引在毫秒内检索出 Top-K 最相近的物品向量。

## 采样 Softmax 与批内负采样

每步都在百万级物品全集上计算完整 Softmax 开销过大，因此双塔模型通常采用**批内负采样（In-Batch Negatives）**：

- 对于包含 `B` 条正样本对 `(u_1, v_1), ..., (u_B, v_B)` 的 mini-batch，同一批次内除 `v_i` 外的其余物品 `v_j`（`j ≠ i`）均作为用户 `u_i` 的负样本。
- 计算 `B × B` 相似度矩阵 `S[i, j] = cos(u_i, v_j) / τ`，其中 `τ` 为温度系数（常见取值为 `0.05`–`0.2`）。
- 在该矩阵上施加交叉熵损失，最大化对角线正样本 `(i, i)` 的概率。

### LogQ 采样纠偏

批内负样本天然按照物品流行度分布采样（越热门的物品出现在批次中的概率越高）。若不纠偏，热门物品会作为负样本被过度惩罚。**LogQ 纠偏**在训练阶段对 logit 做如下修正：

```text
logit_corrected(u, i) = sim(u, i) / τ - log(P(i))
```

其中 `P(i)` 是物品 `i` 在训练数据流中的估计采样概率。线上服务时去掉 `- log(P(i))`（或按需调权以控制热门压制力度）。

## 关键工程权衡

- **无早期特征交叉**：因为用户与物品特征在最后内积前无法交互，双塔模型难以捕捉“用户 5 分钟前刚点过这个品牌”这类细粒度交叉，这类建模交由**精排**阶段完成。
- **困难负样本（Hard Negatives）**：纯随机/批内负样本往往过于简单。混入一定比例的困难负样本（如已曝光未点击、或语义相近但未交互的物品）能显著锐化决策边界，但需防止过多假负样本伤害召回率。
- **ANN 索引选型**：
  - **IVF-PQ**：内存占用极低，适合亿级向量检索。
  - **HNSW**：在内存充足时可提供极高的召回率与极低延迟。

## 参考文献

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., Yang, J., Hong, L., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW)](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
