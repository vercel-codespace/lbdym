---
sidebar_position: 1
slug: /intro
---

# Recommendation Algorithms Overview

Recommendation systems predict which items (products, articles, videos, songs, or connections) are most relevant to a specific user in a given context. Rather than relying on a single monolithic model, modern production recommender systems use a **multi-stage funnel architecture** to balance relevance, latency, and diversity across millions of candidate items.

## The Multi-Stage Pipeline

When serving a user request under tight latency budgets (typically 50–200 ms end to end), scoring every item in a catalog of millions with a heavy neural network is infeasible. Instead, systems narrow the candidate pool progressively:

```text
Full Item Catalog (10^6 - 10^8 items)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. Retrieval / Recall (10^2 - 10^3)     │  Fast candidate generation (CF, Two-Tower + ANN, Rules)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. Coarse Ranking (optional, ~10^2)     │  Lightweight model to prune candidates quickly
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. Fine Ranking (~10 - 50)              │  Rich feature-crossing / sequence models (DeepFM, DCN, DIN)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. Re-ranking (Top-K shown to user)     │  Diversity (MMR/DPP), business rules, deduplication, pacing
└─────────────────────────────────────────┘
```

### Stage Responsibilities

| Stage | Goal | Typical Candidate Size | Common Algorithms |
| --- | --- | --- | --- |
| **Retrieval (Recall)** | Maximize coverage of relevant items with very low latency | Millions → Hundreds | ItemCF, Swing, Matrix Factorization, Two-Tower + ANN |
| **Coarse Ranking** | Filter multi-channel recall results cheaply | Thousands → Hundreds | Logistic Regression, lightweight MLP, distilled models |
| **Fine Ranking** | Predict exact engagement objectives (CTR, CVR, watch time) | Hundreds → Tens | FM, Wide & Deep, DeepFM, DCN, DIN, Multi-Task (MMoE) |
| **Re-ranking** | Optimize list-level experience rather than pointwise scores | Tens → Final Top-K | MMR, DPP, Listwise Transformers, business constraints |

## Explicit vs. Implicit Feedback

Recommendation models learn from two main classes of user signals:

- **Explicit feedback**: Direct user expressions of preference such as 1–5 star ratings, likes/dislikes, or reviews. High signal clarity, but sparse because most users rarely rate items.
- **Implicit feedback**: Behavioral logs such as clicks, views, dwell time, add-to-cart, purchases, or skips. Abundant and reflects real behavior, but noisy (a missing click does not always mean dislike; a click can be accidental).

Modern large-scale systems rely primarily on **implicit feedback**, often combining multiple objectives (click, completion, like, purchase) via multi-task learning.

## Documentation Roadmap

- **End-to-End Intuition**: [How a Recommendation Request Works](./request-walkthrough) — trace one real user request across all stages with concrete numbers.
- **Fundamentals**: [Collaborative Filtering](./fundamentals/collaborative-filtering), [Content-Based Filtering](./fundamentals/content-based), and [Matrix Factorization](./fundamentals/matrix-factorization).
- **Deep Learning Models**: [Two-Tower Retrieval](./deep-learning/two-tower-retrieval), [CTR & Feature-Crossing Ranking](./deep-learning/ctr-ranking), and [Sequential Recommendation](./deep-learning/sequential-recommendation).
- **Evaluation & Production**: [Evaluation Metrics](./evaluation-and-serving/evaluation-metrics), [Cold Start & Re-ranking](./evaluation-and-serving/cold-start-and-reranking), [Feature Engineering & Sampling](./evaluation-and-serving/feature-engineering-and-data), [Online Serving & ANN Search](./evaluation-and-serving/serving-architecture-and-ann), and [Biases & Troubleshooting Playbook](./evaluation-and-serving/debugging-and-biases).
- **Practical Tutorials**: [End-to-End Implementation](./practical-tutorials/end-to-end-implementation), [E-Commerce](./practical-tutorials/ecommerce-recommendation), [Short-Video Feed](./practical-tutorials/short-video-feed), [News & Social Feeds](./practical-tutorials/news-and-social-feed), and [Hands-On Lab: Mini Multi-Stage Recommender](./practical-tutorials/hands-on-mini-recsys).
- **Glossary**: [Glossary of Terms](./glossary).
- **References**: [Further Reading & Paper Index](./references).

## References

- Ricci, F., Rokach, L., & Shapira, B. (Eds.). *Recommender Systems Handbook*. Springer.
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
