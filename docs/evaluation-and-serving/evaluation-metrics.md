---
sidebar_position: 1
---

# Evaluation Metrics

Evaluating a recommendation algorithm requires looking beyond a single accuracy score. Offline metrics guide rapid model iteration, while online A/B tests validate real user impact.

## Offline Retrieval & Top-K Ranking Metrics

Suppose the system outputs an ordered Top-K recommendation list `L_K` for user `u`, and `G_u` is the set of held-out relevant items for user `u`.

### Precision@K and Recall@K

- **Precision@K**: Fraction of recommended Top-K items that are relevant.
  ```text
  Precision@K = |L_K ∩ G_u| / K
  ```
- **Recall@K**: Fraction of all relevant items captured in the Top-K list.
  ```text
  Recall@K = |L_K ∩ G_u| / |G_u|
  ```
  *Recall@K (often at K = 50, 100, or 500) is the primary offline metric for the **Retrieval** stage.*

### NDCG@K (Normalized Discounted Cumulative Gain)

Precision and Recall ignore **where** relevant items appear within the Top-K list. **NDCG@K** rewards placing highly relevant items near the top using logarithmic position discounting:

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

where `IDCG@K` is the maximum possible DCG@K achieved by an ideal ordering.

### MRR (Mean Reciprocal Rank)

Measures how early the **first** relevant item appears in the ranked list:

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

Useful for search-like recommendations where finding one exact match quickly matters most.

## Offline CTR / Calibration Metrics

For fine-ranking models predicting probabilities (such as CTR or CVR):

- **AUC (ROC-AUC)**: Probability that a randomly chosen positive pair is scored higher than a randomly chosen negative pair. Measures global ranking quality across all requests.
- **GAUC (Group AUC)**: Computes AUC **per user** and takes a weighted average (weighted by impressions or clicks). Because ranking happens *within* a single user's feed, **GAUC correlates much better with online CTR than global AUC**.
- **LogLoss (Binary Cross-Entropy)**: Measures probability calibration—critical when predicted CTR is multiplied by bids in advertising (`eCPM = pCTR · bid`) or combined across multiple tasks.

## Beyond-Accuracy Metrics

Optimizing relevance alone often collapses recommendations into repetitive, popular items. Track these guardrails alongside accuracy:

- **Catalog Coverage**: Percentage of unique items in the catalog recommended to at least one user.
- **Intra-List Diversity (ILD)**: Average pairwise dissimilarity among items in the same recommendation list.
- **Novelty / Long-Tail Exposure**: How often non-blockbuster or fresh items receive impressions.

## Online A/B Testing

Offline metrics suffer from **exposure bias** (you only observe feedback on items the previous production model chose to show). Every major change should be validated via randomized online A/B testing:

- **Short-term engagement**: CTR, Conversion Rate (CVR), Average Dwell Time, Completion Rate.
- **Long-term health**: Daily/Weekly Active Users (DAU/WAU), User Retention, Revenue per User (ARPU), Unsubscribe / Hide rates.
- **System guardrails**: P99 latency, error rate, and compute cost per thousand requests (QPS budget).

## References

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
