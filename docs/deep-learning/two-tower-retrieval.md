---
sidebar_position: 1
---

# Two-Tower Retrieval

The **Two-Tower (Dual Encoder)** architecture is the standard deep learning model for the **retrieval (candidate generation)** stage at scale. It generalizes Matrix Factorization by encoding rich user, context, and item features through two separate neural networks.

## Architecture

```text
User & Context Features                 Item Features
(user ID, history, device, time)        (item ID, category, text, creator)
            │                                       │
            ▼                                       ▼
   ┌─────────────────┐                     ┌─────────────────┐
   │   User Tower    │                     │   Item Tower    │
   │ (Embeddings+MLP)│                     │ (Embeddings+MLP)│
   └─────────────────┘                     └─────────────────┘
            │                                       │
            ▼                                       ▼
     User Vector u ∈ R^d                     Item Vector v ∈ R^d
            └───────────────► dot(u, v) ◄───────────┘
                           (or cosine / τ)
```

Because the two towers interact **only** at the final dot product (or cosine similarity), the system can decouple offline indexing from online serving:

1. **Offline**: Compute item embeddings `v_i` for the entire catalog and index them into an **Approximate Nearest Neighbor (ANN)** vector store (e.g., FAISS, ScaNN, HNSW, or Milvus).
2. **Online**: Given a request, run **only the User Tower** once to produce `u`, then query the ANN index for the Top-K closest item vectors in milliseconds.

## Training with Sampled Softmax & In-Batch Negatives

Training a softmax over millions of items at every step is computationally prohibitive. Two-Tower models typically use **in-batch negative sampling**:

- For a mini-batch of `B` positive pairs `(u_1, v_1), ..., (u_B, v_B)`, every item `v_j` (`j ≠ i`) in the same batch acts as a negative example for user `u_i`.
- Compute the `B × B` similarity matrix `S[i, j] = cos(u_i, v_j) / τ`, where `τ` is a temperature hyperparameter (e.g., `0.05`–`0.2`).
- Apply cross-entropy loss so the diagonal entries `(i, i)` maximize probability.

### LogQ Correction for Sampling Bias

In-batch negatives are naturally sampled proportional to item popularity (more popular items appear in more batches). Without correction, popular items get penalized excessively as negatives. **LogQ correction** adjusts logits during training:

```text
logit_corrected(u, i) = sim(u, i) / τ - log(P(i))
```

where `P(i)` is the estimated sampling probability of item `i` in the training stream. At serving time, the `- log(P(i))` correction is removed (or tuned if popularity dampening is desired).

## Key Engineering Trade-offs

- **No Early Cross-Features**: Because user and item features cannot cross before the final dot product, Two-Tower models cannot capture fine-grained interactions like "user clicked this exact brand 5 minutes ago". That is left to the **Fine Ranking** stage.
- **Hard Negatives**: Pure random/in-batch negatives are often too easy to distinguish. Mixing in **hard negatives** (e.g., items impressed to the user but not clicked, or moderately similar items) sharpens the decision boundary—though overusing false negatives can hurt recall.
- **ANN Index Selection**:
  - **IVF-PQ**: Memory-efficient for hundreds of millions of vectors.
  - **HNSW**: Very high recall and low latency when memory budget allows.

## References

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., Yang, J., Hong, L., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW)](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
