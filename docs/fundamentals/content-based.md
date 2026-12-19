---
sidebar_position: 2
---

# Content-Based Filtering

The shop adds a new pair of running shoes. Nobody has clicked them yet. Can Alice still get a recommendation for them? Yes. **Content-based filtering** compares what the shop knows about each product with what Alice has shown interest in. A detail such as the product category is called a **feature**.

## How a category becomes a score

1. **Describe each product.** A **vector** is an ordered list of numbers. Use three positions for `[shoes, socks, nutrition]`. A `1` marks the product’s category, so Pro shoes become `[1, 0, 0]` and trail socks become `[0, 1, 0]`.
2. **Build Alice’s profile.** Alice clicked both. Average each position across the two products to get `[0.5, 0.5, 0]`.
3. **Score the candidates.** Look up each product’s category in the profile. The new shoes score `0.5` and the energy gel scores `0`. These are scores for comparing products. A zero tells us only that Alice hasn’t clicked anything in that category.

[Collaborative filtering](./collaborative-filtering) picked up a link between shoes and gel that these categories miss. Combining both approaches gives Alice a chance to discover the gel as well as the new shoes.

Here we chose what each position in a vector means. Can a model learn those patterns for itself? See [matrix factorization](./matrix-factorization).

## More ways to describe products (optional)

- **Structured metadata**: One-hot or multi-hot encodings of genre, brand, author, price bucket, language, or location.
- **Text content**:
  - Classical: **TF-IDF** or **BM25** over titles, descriptions, and tags.
  - Modern: Pretrained dense embeddings from language models (e.g., sentence transformers).
- **Multimodal content**: Vision encoders (e.g., CLIP/ViT) for product photos or video thumbnails, and audio encoders for music or podcasts.

### Building the User Profile

To give recent clicks more influence, assign each item `i` in the user’s history `H(u)` a positive weight `a_i`. Multiply each product vector `x_i` by its weight, add the results, then divide by the total weight to get the profile `p_u`.

```text
a_i = w(u, i) · decay(t_now - t_i)
p_u = (Σ_{i ∈ H(u)} a_i · x_i) / (Σ_{i ∈ H(u)} a_i)
```

Here `w(u, i)` reflects engagement strength (e.g., purchase > bookmark > click) and `decay(Δt) = exp(-λ · Δt)` down-weights older interactions.

If the history is empty, start with categories the user selects or show popular items.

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

A **hybrid** system can combine the two sources of evidence at different points in the recommendation process.

- **Multi-channel retrieval**: Run content-based recall and collaborative recall in parallel, then merge candidates before ranking.
- **Feature fusion**: Feed content embeddings alongside collaborative ID embeddings into a unified deep ranking model (such as Wide & Deep or DeepFM).
- **Fallback / Switching**: Use content-based recommendations for cold items or users with few interactions, gradually shifting weight toward collaborative signals as interaction volume grows.

## References

- Pazzani, M. J., & Billsus, D. (2007). [Content-Based Recommendation Systems](https://doi.org/10.1007/978-3-540-72079-9_10). In *The Adaptive Web*, Springer.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). [Content-based Recommender Systems: State of the Art and Trends](https://doi.org/10.1007/978-0-387-85820-3_3). In *Recommender Systems Handbook*, Springer.
