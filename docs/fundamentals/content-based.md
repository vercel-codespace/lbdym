---
sidebar_position: 2
---

# Content-Based Filtering

**Content-Based Filtering** recommends items whose attributes match a user's historical preferences. Unlike collaborative filtering, it relies on **item features** (text, tags, categories, images, audio, structured metadata) rather than cross-user overlap.

## How It Works

A content-based pipeline consists of three stages:

1. **Item Representation**: Convert each item into a numerical feature vector `x_i`.
2. **User Profile Construction**: Aggregate the vectors of items the user interacted with positively into a user profile vector `p_u`.
3. **Matching & Scoring**: Rank unseen candidate items by similarity to `p_u` (e.g., cosine similarity or a learned classifier).

### Item Feature Extraction

- **Structured metadata**: One-hot or multi-hot encodings of genre, brand, author, price bucket, language, or location.
- **Text content**:
  - Classical: **TF-IDF** or **BM25** over titles, descriptions, and tags.
  - Modern: Pretrained dense embeddings from language models (e.g., sentence transformers).
- **Multimodal content**: Vision encoders (e.g., CLIP/ViT) for product photos or video thumbnails, and audio encoders for music or podcasts.

### Building the User Profile

A simple yet effective user profile is a weighted average of interacted item vectors, incorporating recency decay so recent interests carry higher weight:

```text
p_u = Σ_{i ∈ H(u)} w(u, i) · decay(t_now - t_i) · x_i
```

where `w(u, i)` reflects engagement strength (e.g., purchase > bookmark > click) and `decay(Δt) = exp(-λ · Δt)` down-weights older interactions.

Alternatively, you can train a per-user (or shared) supervised model predicting whether user `u` will engage with an item given `(user_features, item_features)`.

## Trade-offs vs. Collaborative Filtering

| Dimension | Content-Based | Collaborative Filtering |
| --- | --- | --- |
| **New Item Cold Start** | Handles well immediately using item metadata | Struggles until interactions accumulate |
| **New User Cold Start** | Needs initial preferences or onboarding tags | Struggles until interactions accumulate |
| **Domain Knowledge** | Requires quality metadata / feature engineering | Domain-agnostic (uses interaction IDs only) |
| **Serendipity** | Lower — tends to stay within familiar topics | Higher — discovers cross-topic patterns via peers |
| **Explainability** | High ("Matches tags: Python, Distributed Systems") | Medium ("Users with similar taste liked this") |

## Hybrid Recommendation Systems

In practice, pure content-based filtering creates a "filter bubble", while pure collaborative filtering suffers on fresh items. Production systems almost always build **hybrids**:

- **Multi-channel retrieval**: Run content-based recall and collaborative recall in parallel, then merge candidates before ranking.
- **Feature fusion**: Feed content embeddings alongside collaborative ID embeddings into a unified deep ranking model (such as Wide & Deep or DeepFM).
- **Fallback / Switching**: Use content-based recommendations for cold items or users with few interactions, gradually shifting weight toward collaborative signals as interaction volume grows.

## References

- Pazzani, M. J., & Billsus, D. (2007). [Content-Based Recommendation Systems](https://doi.org/10.1007/978-3-540-72079-9_10). In *The Adaptive Web*, Springer.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). [Content-based Recommender Systems: State of the Art and Trends](https://doi.org/10.1007/978-0-387-85820-3_3). In *Recommender Systems Handbook*, Springer.
