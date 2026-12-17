---
sidebar_position: 5
---

# Biases, Pitfalls & Troubleshooting Playbook

Even mathematically sound models often underperform in production due to **feedback biases** and subtle engineering bugs. This page summarizes the major biases in recommender systems and provides a practical troubleshooting playbook.

## Common Recommendation Biases & How to Debias

### 1. Position Bias

Users click slot #1 far more often than slot #10 simply because they look at the top of the screen first—not necessarily because slot #1 is better.

- **Symptom**: The model memorizes whatever the previous ranker put at the top, stalling improvement.
- **Solutions**:
  - **Position Feature + Inference Zeroing (PAL / Position-Aware Modeling)**: Include `position` as a feature (or shallow side tower) *during training* so the main tower learns true relevance; at *serving time*, set `position = 0` (or drop the position tower) for all candidates.
  - **Inverse Propensity Scoring (IPS)**: Reweight training samples by `1 / P(examined | position)`, estimated from small randomized swap experiments.

### 2. Popularity Bias (Rich-Get-Richer)

Popular items get more impressions → more clicks → even higher predicted scores → niche and fresh items starve.

- **Symptom**: High offline AUC, low catalog coverage, stagnant long-tail discovery.
- **Solutions**:
  - Apply **logQ correction** in Two-Tower in-batch softmax training (`logit_corrected = logit - log(p_item)`).
  - Penalize hub items in ItemCF (`1 / sqrt(|N(i)| · |N(j)|)` or Swing similarity).
  - Reserve dedicated exploration traffic or boost freshness in re-ranking.

### 3. Selection / Exposure Bias

You only observe clicks on items the **current system decided to display**. Unshown items are invisible in your training logs.

- **Symptom**: Offline evaluation favors models similar to the legacy production model and underestimates genuinely different retrieval channels.
- **Solutions**:
  - Mix uniform random negatives alongside impressed negatives when training retrieval models.
  - Collect a small **randomized exploration slice** (e.g., 0.5%–1% of traffic) to create unbiased offline evaluation benchmarks.

### 4. Feedback Loops & Echo Chambers

A user clicks one sensational or narrow topic → the model floods the feed with that topic → the user keeps clicking out of lack of alternatives → long-term retention drops.

- **Solutions**:
  - Track **long-term retention**, **Intra-List Diversity (ILD)**, and **negative feedback (hide/report/quick-bounce)** as A/B test guardrails.
  - Use [MMR / DPP diversity re-ranking](./cold-start-and-reranking) and category/creator pacing caps.

## Why Offline Metrics Improve While Online Metrics Drop

One of the most frustrating moments in RecSys engineering is seeing `+0.5%` offline GAUC turn into `-1.0%` online CTR. Check these five causes in order:

1. **Train–Serve Feature Skew**: A feature has slightly different distributions, null handling, or staleness online vs. offline. Compare logged serving feature histograms against offline training histograms.
2. **Offline Objective Mismatch**: Optimizing pure click prediction (`pCTR`) often boosts clickbait that hurts dwell time, purchases, or retention.
3. **Latency Regression**: A heavier model adds `+40 ms` latency—causing more users to abandon before the feed renders or triggering timeouts/fallbacks.
4. **Calibration Drift**: Rank order (AUC) improved, but predicted probabilities shifted (`mean(pCTR) = 0.08` when true CTR is `0.04`), breaking downstream multi-task blending (`w1 · pCTR + w2 · pCVR`) or ad eCPM formulas.
5. **Sample Leakage**: Offline evaluation accidentally leaked future stats or unviewed negatives (see [Feature Engineering & Leakage Prevention](./feature-engineering-and-data)).

## Production Troubleshooting Matrix

| Symptom | Most Likely Root Causes | Concrete First Checks |
| --- | --- | --- |
| **Online CTR suddenly dropped after deploy** | Feature schema mismatch, ID mapping/vocab misalignment, broken serialization, or timeout fallback triggered | Check fallback rate & P99 latency; inspect feature null-rate dashboard; compare model score distribution vs. previous version |
| **Model outputs near-constant scores for all items** | Feature normalization bug (all NaNs/zeros), dead ReLU/exploding gradient, or ID hash mismatch | Log raw input tensors for 10 sample requests; check variance of predicted scores and embedding norms |
| **New items receive zero impressions** | Missing content-based/fresh recall channel, unsmoothed item CTR (`0/0`), or stale ANN index | Verify item appears in fresh recall channel; confirm Bayesian smoothing prior `α`; check ANN index refresh lag |
| **Feed shows repetitive / duplicate items** | Seen-item filter expired/broken, missing deduplication across recall channels, or re-ranker bypassed | Inspect `seen_items` Redis TTL; verify item-ID dedup before ranking; check scatter/diversity rules in re-ranker |
| **P99 latency spiked** | Large candidate fan-out, unbatched model inference, Redis hot-key contention, or GC pauses | Break down trace timings per stage; cap candidate count per stage; enable in-process LRU cache for hot item features |
| **High CTR but falling retention / GMV** | Clickbait amplification, single-objective optimization, or weak negative-feedback penalties | Audit top-impressed items manually; add dwell-time / completion / purchase tasks and penalize quick-bounces (`< 3s`) |

## Practical Pre-Launch Rollout Discipline

Before shipping any new retrieval or ranking model to 100% of users:

1. **Shadow Traffic (Dark Launch)**: Mirror live requests to the new model without affecting users; verify P99 latency, error rate, null feature rate, and score distribution.
2. **Manual Sanity Inspection ("Eyeball Test")**: Inspect the actual Top-10 recommendations for 10–20 real or persona test accounts (new user, power user, niche interest). Humans spot obvious bugs (duplicates, wrong language, stale items) faster than any metric.
3. **Interleaving or Small A/B Ramp**: Ramp `1% -> 5% -> 20% -> 50% -> 100%`, monitoring guardrails (latency, hide rate, coverage, calibration) at every step.

## References

- Chen, J., Dong, H., Wang, X., Feng, F., Wang, M., & He, X. (2023). [Bias and Debias in Recommender System: A Survey and Future Directions](https://arxiv.org/abs/2010.03240). *ACM TOIS*, 41(3).
- Guo, H., et al. (2019). [PAL: A Position-Bias Aware Learning Framework for CTR Prediction in Live Recommender Systems](https://doi.org/10.1145/3298689.3347033). *ACM RecSys 2019*.
- Joachims, T., Swaminathan, A., & Schnabel, T. (2017). [Unbiased Learning-to-Rank with Biased Feedback](https://arxiv.org/abs/1608.04468). *ACM WSDM 2017*.
- Zinkevich, M. (2017). [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml). Google.
