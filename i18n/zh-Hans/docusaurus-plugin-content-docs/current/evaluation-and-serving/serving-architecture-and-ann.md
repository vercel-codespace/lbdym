---
sidebar_position: 4
---

# 在线服务架构与向量检索（ANN）

再优秀的离线模型，如果上线后频繁超时，也无法产生任何业务价值。生产级推荐系统通常将计算任务划分为**三层速度架构**——离线层（Offline）、近线层（Nearline）与在线层（Online）——把重计算前置消化，确保面向用户的在线请求稳定控制在 `100 ms` 以内。

## 三层在线服务架构

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 离线层 OFFLINE TIER（小时级 / 天级：Spark、Hive、PyTorch / TensorFlow）   │
│  - 基于历史日志训练召回与排序模型                                          │
│  - 导出全量物品向量 -> 构建 ANN 向量索引                                   │
│  - 计算 ItemCF 相似度表与 7 天 / 30 天统计特征                             │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ 模型权重与索引                            │ 离线批处理特征
                ▼                                         ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│ 近线层 NEARLINE TIER（秒级：   │         │ 在线特征与索引层               │
│ Kafka + Flink / 流式计算任务） │────────▶│  - 特征存储（Redis / KV）      │
│  - 更新用户最近 N 次点击序列   │         │  - ANN 索引（FAISS / Milvus）  │
│  - 更新已读/已购过滤集合       │         │  - 物品元数据与实时库存        │
│  - 为新发布物品增量建索引      │         └───────────────┬───────────────┘
└───────────────▲───────────────┘                         │ 低延迟查询
                │ 曝光与行为事件流                          ▼
┌───────────────┴─────────────────────────────────────────────────────────┐
│ 在线服务层 ONLINE SERVING TIER（< 100 ms：Go / C++ / Rust + ONNX / Triton）│
│  请求接入 -> 拉取特征 -> 多路并行召回 -> 精排打分 -> 重排与规则过滤         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 为什么要划分三层？

- **离线层（Offline）**负责消化海量数据（十亿级样本、GPU 模型训练、全库物品向量生成）。
- **近线层（Nearline）**弥补时效性短板（点击后 1–5 秒内更新用户实时意图，数分钟内将新品纳入检索索引）。
- **在线层（Online）**只专注极速查询、批量模型推理与确定性业务规则执行。

## 近似最近邻（ANN）向量检索

在[双塔召回模型](../deep-learning/two-tower-retrieval)中，用户塔在请求时实时产出 `d` 维向量 `v_u`（如 `d = 64` 或 `128`），系统据此在数百万预计算的物品向量 `{v_i}` 中检索最相近的候选。

全量暴力精确检索的复杂度为 `O(N · d)`，在百万级物品库上完全无法满足在线延迟要求。**ANN 索引**通过牺牲极微小的精确召回率（例如达到暴力搜索 Top-K 的 95%–99%），换取 `10x–1000x` 的查询加速。

### 如何选择 ANN 索引

| 索引类型 | 核心原理 | 优势 | 劣势 | 适用场景 |
| --- | --- | --- | --- | --- |
| **Flat（精确检索）** | 暴力计算内积或 L2 距离 | 100% 召回率，零建索引开销 | 超过约 10 万向量后明显变慢 | 小规模物品库（`< 100k` 物品）或离线基准评测 |
| **IVF-Flat** | K-means 聚类分桶（`nlist`），查询最近的 `nprobe` 个桶 | 内存占用低，易于在速度与召回率间调参 | 需要聚类训练步骤；超高召回率下慢于 HNSW | 中大规模物品库（`100k–10M`） |
| **IVF-PQ** | IVF + 乘积量化（将向量压缩为短编码） | 内存占用缩减 `4x–16x` | 除非用原始向量二次精算，否则召回率偏低 | 内存受限的超大规模物品库（`10M–1B`） |
| **HNSW** | 多层可导航近邻图（分层小世界图） | 查询极快（`1–5 ms`）且召回率高（`> 98%`） | 内存占用较高；删除与原地更新较慢 | 绝大多数生产级召回场景（`100k–50M`） |
| **ScaNN** | 面向内积优化的各向异性向量量化 | 最大内积检索（MIPS）下的业界领先速度/召回权衡 | 调优门槛相对较高 | 大规模内积向量召回 |

### 极简 FAISS HNSW 示例（Python）

```python
import faiss
import numpy as np

dim = 64
num_items = 100_000

# 模拟物品塔预先生成的、经过 L2 归一化的物品向量
rng = np.random.default_rng(42)
item_vecs = rng.standard_normal((num_items, dim)).astype("float32")
faiss.normalize_L2(item_vecs)

# 使用内积构建 HNSW 索引（L2 归一化后，内积等价于余弦相似度）
index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 128
index.add(item_vecs)

# 在线查询：为单个用户向量检索 Top-200 候选物品
index.hnsw.efSearch = 64
user_vec = rng.standard_normal((1, dim)).astype("float32")
faiss.normalize_L2(user_vec)

scores, item_ids = index.search(user_vec, 200)
print("Top-5 retrieved item IDs:", item_ids[0][:5])
```

### ANN 工程实践建议

- **元数据过滤（Metadata Filtering）**：当业务需要按 `country`、`language` 或 `in_stock = true` 过滤时，应适当超额召回（如先取 Top-500 再后置过滤），或采用原生支持过滤的向量数据库（Milvus、Qdrant、Vespa），防止过滤后结果为空。
- **索引热切换（Hot-Swap）**：在离线或影子分片上构建新版 ANN 索引，用黄金查询集校验召回率无异常后，通过原子指针切换无缝上线，避免阻塞线上流量。

## 延迟预算分配与优雅降级

切忌等到线上故障发生时才考虑超时兜底。必须为每个阶段明确分配**延迟预算与超时阈值**：

| 阶段 | 目标 P50 | 超时预算 | 超时降级策略 |
| --- | --- | --- | --- |
| 特征拉取（Feature Store） | `5 ms` | `15 ms` | 使用默认/缓存用户画像与全局热门先验 |
| 多路并行召回 | `15 ms` | `30 ms` | 直接使用按时返回的那几路召回结果继续流转 |
| 精排模型推理 | `25 ms` | `45 ms` | 降级为粗排分数或轻量级 GBDT 模型 |
| 重排与规则过滤 | `8 ms` | `15 ms` | 仅做最简去重后直接返回高分列表 |
| **端到端总计** | **`~55 ms`** | **`100 ms`** | **返回缓存的热门/运营精选流（绝不返回 HTTP 500）** |

### 高收益延迟优化手段

1. **候选批量推理（Batch Candidate Scoring）**：将单次请求的全部 `100` 个候选合并为一个批量矩阵请求发给 ONNX Runtime / TensorRT / Triton，切勿发起 100 次单物品 RPC。
2. **用户侧特征计算共享**：在单次请求中只计算**一次**用户塔或用户历史序列的嵌入表示，再广播复用给全部 `M` 个候选物品，避免重复计算 `M` 遍。
3. **热门物品特征本地缓存**：将最热门的 Top 5% 物品（往往承载 60%–80% 的线上流量）缓存在服务进程内的 LRU 缓存中，大幅削减 Redis QPS。
4. **熔断与动态限流降载**：遭遇突发流量高峰时，动态收紧精排候选数量（如从 `200` 下调至 `60`），平滑保护 P99 延迟。

## 参考文献

- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
- Guo, R., et al. (2020). [Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)](https://arxiv.org/abs/1908.10396). *ICML 2020*.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media.
