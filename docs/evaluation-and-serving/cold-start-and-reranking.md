---
sidebar_position: 2
---

# Cold Start & Re-ranking

Even the strongest retrieval and ranking models face two recurring production challenges: making good decisions when historical data is missing (**cold start**) and assembling a cohesive final page (**re-ranking**).

## Tackling the Cold Start Problem

Cold start appears in two distinct forms:

### 1. New User Cold Start

A brand-new user has no interaction history. Effective mitigation strategies include:

- **Contextual & Popularity Fallbacks**: Serve globally popular or trending items segmented by coarse context (country, language, device, time of day, referrer).
- **Onboarding Preferences**: Ask new users to pick 3–5 topics or creators during signup to seed an initial content-based profile.
- **Fast Real-Time Feedback Loops**: Update session-based features within seconds of a user's very first clicks or skips so the feed adapts within the same visit.

### 2. New Item Cold Start

A freshly published article, video, or product has zero clicks, causing collaborative models to ignore it indefinitely.

- **Content Embeddings**: Initialize item representations from text, image, or metadata encoders (see [Content-Based Filtering](../fundamentals/content-based)).
- **Guaranteed Exploration Traffic**: Allocate a small traffic quota (e.g., 2%–5% of impressions) to test fresh items on targeted cohorts and collect early engagement signals.
- **Exploration vs. Exploitation (Bandits)**:
  - **Epsilon-Greedy**: With probability `ε`, insert an exploratory item instead of the greedy top choice.
  - **UCB (Upper Confidence Bound)**: Boost items with high uncertainty: `score(i) = mean_reward(i) + c · sqrt(ln(N) / n_i)`.
  - **Thompson Sampling**: Sample reward estimates from each item's posterior distribution (e.g., Beta distribution for clicks) and pick the highest sample.

## Re-ranking: From Pointwise Scores to Optimal Lists

Fine-ranking models score each candidate **independently** (`score(u, i)`). Simply sorting by raw score can produce a poor user experience—for example, showing five near-identical products or four videos from the same creator in a row.

The **Re-ranking** stage optimizes the **entire output list** jointly.

### Maximal Marginal Relevance (MMR)

MMR greedily selects the next item to balance relevance against redundancy with already selected items `S`:

```text
next_item = argmax_{i ∈ R \ S} [ λ · rel(u, i) - (1 - λ) · max_{j ∈ S} sim(i, j) ]
```

- `λ = 1.0`: Pure relevance sorting.
- Lower `λ`: Stronger diversity penalty against redundant items.

### Determinantal Point Processes (DPP)

**DPP** models both item quality and global set diversity mathematically via the determinant of a kernel matrix `L`, where diagonal entries capture item relevance and off-diagonal entries capture pairwise similarity. Greedy MAP inference for DPP runs fast enough for online Top-K re-ranking (typically `K ≤ 50`).

### Practical Business & Product Constraints

In addition to algorithmic diversity, production re-rankers enforce deterministic rules:

- **Deduplication & Seen-Item Filtering**: Remove items the user already viewed, purchased, or dismissed (often using Bloom filters or Redis sets).
- **Scatter / Pacing Rules**: Limit consecutive items from the same author, brand, or category (e.g., "at most 1 item per creator within any window of 5 slots").
- **Slot Blending**: Merge organic recommendations with sponsored items, editorial picks, or fresh cold-start items at controlled positions.

## References

- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). *WWW 2010*.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *ACM SIGIR 1998*.
- Chen, L., Zhang, G., & Zhou, E. (2018). [Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity](https://arxiv.org/abs/1709.05135). *NeurIPS 2018*.
