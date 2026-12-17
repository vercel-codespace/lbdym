---
sidebar_position: 4
---

# Online Serving Architecture & Vector Search (ANN)

A great offline model creates zero value if it times out in production. Production recommender systems split work across **three speed tiers**—Offline, Nearline, and Online—so that heavy computation runs ahead of time while user-facing requests stay under `100 ms`.

## The Three-Tier Serving Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ OFFLINE TIER (Hours / Daily: Spark, Hive, PyTorch / TensorFlow)         │
│  - Train retrieval & ranking models on historical logs                  │
│  - Export item embeddings -> build ANN index                            │
│  - Compute ItemCF tables & 7d/30d statistical features                  │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ model weights & indexes                 │ batch features
                ▼                                         ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│ NEARLINE TIER (Seconds:       │         │ ONLINE FEATURE & INDEX LAYER  │
│ Kafka + Flink / Stream Jobs)  │────────▶│  - Feature Store (Redis/KV)   │
│  - Update last-N user clicks  │         │  - ANN Index (FAISS/Milvus)   │
│  - Update seen-item filter    │         │  - Item Metadata & Inventory  │
│  - Index newly published items│         └───────────────┬───────────────┘
└───────────────▲───────────────┘                         │ low-latency lookup
                │ impression & action events              ▼
┌───────────────┴─────────────────────────────────────────────────────────┐
│ ONLINE SERVING TIER (< 100 ms: Go / C++ / Rust + ONNX / Triton)         │
│  Request -> Feature Fetch -> Parallel Recall -> Ranking -> Re-rank      │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why Three Tiers?

- **Offline** handles massive data volume (billions of rows, GPU model training, full-catalog embedding generation).
- **Nearline** bridges freshness (updating user intent within 1–5 seconds after a click, and indexing brand-new items within minutes).
- **Online** focuses purely on ultra-fast lookup, batched model inference, and deterministic business rules.

## Approximate Nearest Neighbor (ANN) Vector Search

In [Two-Tower Retrieval](../deep-learning/two-tower-retrieval), the user tower produces a `d`-dimensional vector `v_u` (e.g., `d = 64` or `128`) at request time, and the system searches millions of precomputed item vectors `{v_i}`.

Brute-force exact search scales as `O(N · d)` and is too slow at millions of items. **ANN indexes** trade a tiny drop in exact recall (e.g., 95%–99% of brute-force Top-K) for `10x–1000x` lower latency.

### Choosing an ANN Index

| Index Type | How It Works | Strengths | Weaknesses | Best For |
| --- | --- | --- | --- | --- |
| **Flat (Exact)** | Brute-force dot product / L2 | 100% recall, zero index build overhead | Slow above ~100k vectors | Small catalogs (`< 100k` items) or ground-truth evaluation |
| **IVF-Flat** | K-means partitions (`nlist`); searches `nprobe` nearest clusters | Low memory overhead, easy to tune speed vs. recall | Needs training step; slower than HNSW at very high recall | Medium-to-large catalogs (`100k–10M`) |
| **IVF-PQ** | IVF + Product Quantization (compresses vectors into short codes) | `4x–16x` smaller RAM footprint | Lower recall unless re-scored with exact vectors | Huge catalogs (`10M–1B`) with tight RAM budgets |
| **HNSW** | Multi-layer navigable proximity graph | Very fast queries (`1–5 ms`) and high recall (`> 98%`) | Higher RAM usage; slower deletes/updates | Most production retrieval workloads (`100k–50M`) |
| **ScaNN** | Anisotropic quantization optimized for inner product | State-of-the-art speed/recall for maximum inner product (MIPS) | More specialized tuning | Large-scale dot-product retrieval |

### Minimal FAISS HNSW Example (Python)

```python
import faiss
import numpy as np

dim = 64
num_items = 100_000

# Precomputed, L2-normalized item embeddings from the Item Tower
rng = np.random.default_rng(42)
item_vecs = rng.standard_normal((num_items, dim)).astype("float32")
faiss.normalize_L2(item_vecs)

# Build an HNSW index using inner product (= cosine similarity after L2 norm)
index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 128
index.add(item_vecs)

# Online query: search Top-200 items for a single user embedding
index.hnsw.efSearch = 64
user_vec = rng.standard_normal((1, dim)).astype("float32")
faiss.normalize_L2(user_vec)

scores, item_ids = index.search(user_vec, 200)
print("Top-5 retrieved item IDs:", item_ids[0][:5])
```

### Practical ANN Tips

- **Metadata Filtering**: If users filter by `country`, `language`, or `in_stock = true`, over-fetch (e.g., request Top-500 before post-filtering) or use filtered vector search (Milvus, Qdrant, Vespa) so you never return empty results.
- **Hot-Swap Index Updates**: Build the new ANN index offline or on a shadow shard, verify recall on a golden query set, and atomically swap pointers without blocking live traffic.

## Latency Budgeting & Graceful Degradation

Never wait until a production outage to think about timeouts. Allocate explicit **per-stage budgets** and timeouts:

| Stage | Target P50 | Timeout Budget | Fallback If Timed Out |
| --- | --- | --- | --- |
| Feature Store Fetch | `5 ms` | `15 ms` | Use default/cached user profile & popular priors |
| Multi-Channel Retrieval | `15 ms` | `30 ms` | Proceed with whichever recall channels responded in time |
| Fine Ranking Inference | `25 ms` | `45 ms` | Fall back to coarse-ranker scores or lightweight GBDT |
| Re-ranking & Filtering | `8 ms` | `15 ms` | Apply minimal deduplication + return top scored items |
| **Total End-to-End** | **`~55 ms`** | **`100 ms`** | **Serve cached trending/editorial feed (never HTTP 500)** |

### High-Impact Latency Optimizations

1. **Batch Candidate Scoring**: Send all `100` candidates for a request in a single batched matrix call to ONNX Runtime / TensorRT / Triton instead of 100 per-item RPCs.
2. **User-Side Computation Sharing**: Compute user-tower features or user-history embeddings **once per request**, then broadcast across all `M` candidate items instead of recomputing them `M` times.
3. **Cache Popular Item Features Locally**: Keep the top 5% hottest items (which often cover 60%–80% of traffic) in an in-process LRU cache to slash Redis QPS.
4. **Circuit Breakers & Shedding**: Under extreme traffic spikes, dynamically shrink fine-ranking candidate count (e.g., from `200` down to `60`) to protect P99 latency cleanly.

## References

- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
- Guo, R., et al. (2020). [Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)](https://arxiv.org/abs/1908.10396). *ICML 2020*.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media.
