---
sidebar_position: 3
---

# Short-Video & Content Feed

Full-screen short-video feeds (such as TikTok, YouTube Shorts, or Instagram Reels) operate in an **immersive, zero-query environment**. Every swipe provides immediate implicit feedback—watch duration, replays, likes, comments, shares, or instant skips—requiring ultra-fast adaptation and careful creator-ecosystem balancing.

## Why Short-Video Differs from Traditional Feeds

- **Implicit Single-Item Immersion**: Users do not choose from a grid of thumbnails; the system decides the exact next video, making **dwell time** and **skip speed** much more informative than binary clicks.
- **High-Frequency Fresh Uploads**: Millions of new videos arrive daily with zero interaction history, so cold-start traffic allocation directly determines creator retention.
- **Multi-Objective Trade-offs**: Maximizing raw watch time alone biases toward overly long or clickbaity videos; healthy platforms jointly optimize completion, likes, follows, shares, and low negative feedback ("Not Interested" / fast swipe-away).

## End-to-End Architecture for Short Video

```text
                 ┌─────────────────────────────────────────┐
                 │  Real-Time Event Stream (Kafka/Flink)   │
                 │  (play_ms, finish, like, fast_skip)     │
                 └───────────────────┬─────────────────────┘
                                     ▼
User Swipe ──► Recall (500+) ──► Coarse Rank (200) ──► Multi-Task Fine Rank (50) ──► Re-rank (Top 6-10)
               ├── Two-Tower ANN                       ├── pFinish                   ├── Author/Topic Scatter
               ├── ItemCF / Swing                      ├── E[WatchTime]              ├── Fresh Traffic Injection
               ├── Follow Graph                        ├── pLike / pShare / pFollow  └── Duplicate Video Filter
               └── Cold-Start Pool                     └── pFastSkip (negative)
```

## Key Technical Solutions

### 1. Eliminating Video-Length Bias in Watch Time

Predicting raw watch seconds causes models to systematically favor 3-minute videos over 15-second videos even when the shorter video is far more engaging. Common production debiasing methods include:

- **Duration-Bucketed Quantiles (D2Q)**: Group videos by duration bucket (e.g., 0–15s, 15–30s, 30–60s, 60s+) and predict the **within-bucket watch-time percentile** rather than raw seconds.
- **Joint Completion + Playtime Targets**: Combine `pFinish` (did the user watch >= 90%?) with normalized watch duration.

### 2. Multi-Task Fine Ranking & Score Fusion

Use **MMoE** or **PLE** to predict 5–8 signals simultaneously from shared video, user, and real-time sequence representations:

```text
final_score =
    w_time   · normalized_watch_time
  + w_finish · pFinish
  + w_like   · pLike
  + w_share  · pShare
  + w_follow · pFollow
  - w_skip   · pFastSkip
  - w_neg    · pNotInterested
```

Weights `(w_time, w_finish, ...)` are tuned via **black-box optimization (e.g., Bayesian Optimization / CMA-ES)** directly against online retention and session-length A/B tests rather than manual guesswork.

### 3. Tiered Traffic Pool for New Video Cold Start

To keep creators motivated and discover breakout content quickly, short-video platforms run a **staged traffic pool**:

1. **Initial Seed Pool (200–500 impressions)**: Match a newly uploaded video via multimodal content embeddings (video frames, audio, ASR transcript, hashtags) to a small, relevant test audience.
2. **Quality Gate Evaluation**: Measure early completion rate, fast-skip rate, and engagement rate against duration-matched baselines.
3. **Progressive Promotion**: Videos clearing the threshold graduate to larger pools (5k → 50k → 500k+ impressions) and enter collaborative recall indices automatically.

### 4. Real-Time Session Adaptation

In short video, a user's mood changes within 30 seconds. Maintain a rolling **real-time session sequence** (last 20–50 played videos, watch ratios, and skips) updated via streaming pipelines within 1–3 seconds so the next page refresh immediately reflects the user's current mood—and quickly backs off from topics they rapidly swiped past.

## Re-ranking & Ecosystem Guardrails

- **Author & Topic Fatigue Control**: Never show two videos from the same creator or the exact same background sound consecutively; cap any single category within a sliding window of 10 videos.
- **Bloom Filter / History Deduplication**: Strictly prevent repeating already-watched videos across sessions.
- **Content Quality & Safety Gate**: Filter policy-violating, low-resolution, or watermarked content before fine ranking.

## References

- Zhao, Z., Hong, L., Wei, L., et al. (2019). [Recommending What Video to Watch Next: A Multitask Ranking System](https://doi.org/10.1145/3298689.3346997). *ACM RecSys 2019*.
- Zhan, R., Pei, C., Su, Q., et al. (2022). [Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation (D2Q)](https://doi.org/10.1145/3534678.3539092). *KDD 2022*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
