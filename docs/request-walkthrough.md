---
sidebar_position: 1.5
---

# How a Recommendation Request Works (Step-by-Step)

To make the [multi-stage pipeline](./intro) concrete, let us trace **one single request** from the moment a user opens an app to the moment ranked items appear on screen—and finally back into the training dataset.

## The Scenario

- **User**: Alice (`u_42`), an existing user who recently clicked running shoes, trail-running socks, and a marathon nutrition article.
- **Context**: Mobile app home feed, Friday at `20:05`, iOS, Wi-Fi.
- **Catalog**: `2,000,000` active items.
- **Latency Budget**: `100 ms` end-to-end.

## End-to-End Request Timeline

```text
t =   0 ms │ Client sends GET /recommend?user_id=u_42&scene=home_feed
           ▼
t =   8 ms │ 1. Feature Fetch (Redis / Online Feature Store)
           │    - User profile: age_bucket=25-34, city=Seattle
           │    - Real-time clicks (last 20): [shoe_101, sock_88, gel_19, ...]
           │    - Seen/purchased bloom filter: 450 recently seen items
           ▼
t =  28 ms │ 2. Multi-Channel Retrieval (in parallel, 2M -> 600 candidates)
           │    - Channel A (ItemCF):         200 items similar to recent clicks
           │    - Channel B (Two-Tower ANN):  250 items via HNSW vector search
           │    - Channel C (Trending/Fresh): 150 popular + cold-start items
           │    - Merge, deduplicate, remove seen/out-of-stock -> 420 candidates
           ▼
t =  40 ms │ 3. Coarse Ranking (optional lightweight model, 420 -> 100)
           │    - Fast inner-product / small MLP prunes weak candidates
           ▼
t =  72 ms │ 4. Fine Ranking (DeepFM / DIN + Multi-Task, 100 -> scored 100)
           │    - Fetch item features + cross with user history
           │    - Predict pCTR, pCVR, and expected dwell time for each item
           ▼
t =  86 ms │ 5. Re-ranking & Business Rules (100 -> Top-5 shown)
           │    - Combine multi-task scores -> MMR diversity -> creator/brand cap
           │    - Inject 1 fresh exploration item at slot #4
           ▼
t =  95 ms │ 6. Response returned to client + Async Impression Log to Kafka
```

## Concrete Worked Example (Inside Ranking & Re-ranking)

Suppose after retrieval and coarse ranking, the fine-ranking model scores the top candidates with a blended utility score:

```text
Score = 1.0 · pCTR + 4.0 · pCVR
```

| Item ID | Title | Category | Brand | pCTR | pCVR | Raw Score |
| --- | --- | --- | --- | --- | --- | --- |
| `i_10` | Carbon Trail Runner Pro | Running Shoes | Brand A | 0.14 | 0.030 | **0.260** |
| `i_11` | Carbon Trail Runner Lite | Running Shoes | Brand A | 0.13 | 0.028 | **0.242** |
| `i_12` | Road Marathon Shoe X | Running Shoes | Brand A | 0.12 | 0.025 | **0.220** |
| `i_25` | Merino Trail Socks (3-Pack) | Accessories | Brand B | 0.11 | 0.024 | **0.206** |
| `i_40` | GPS Running Watch S3 | Wearables | Brand C | 0.09 | 0.022 | **0.178** |
| `i_99` | New Electrolyte Gel Pack *(fresh)* | Nutrition | Brand D | 0.05 | 0.010 | **0.090** |

### What happens WITHOUT Re-ranking?

Sorting strictly by `Raw Score` gives:
`[i_10, i_11, i_12, i_25, i_40]`

- Slots 1–3 are **three nearly identical running shoes from the same brand (Brand A)**.
- If Alice is not ready to buy shoes right now, the entire first screen feels repetitive and wasted.
- Fresh item `i_99` never gets exposure, so it remains stuck in cold start.

### What happens WITH Re-ranking?

Applying three simple re-ranking rules:
1. **Brand scatter**: at most 1 item per brand in the top 3 slots.
2. **MMR diversity**: penalize items from the same category as already selected items.
3. **Cold-start exploration**: reserve slot #4 for a relevant fresh item (`i_99`).

The final served Top-5 becomes:

| Slot | Item ID | Why It Landed Here |
| --- | --- | --- |
| **1** | `i_10` (Carbon Trail Runner Pro) | Highest blended score (`0.260`) |
| **2** | `i_25` (Merino Trail Socks) | High score (`0.206`) + different category & brand (`i_11`, `i_12` deferred) |
| **3** | `i_40` (GPS Running Watch S3) | Complementary category + strong conversion value |
| **4** | `i_99` (New Electrolyte Gel Pack) | Targeted cold-start exploration matching Alice's nutrition click |
| **5** | `i_11` (Carbon Trail Runner Lite) | Strong second shoe option placed after diversity window |

## Closing the Feedback Loop

The request does **not** end when the screen renders:

1. **Impression Log**: The server logs `(request_id, user_id=u_42, shown_items=[i_10, i_25, i_40, i_99, i_11], positions=[1..5], model_version="ranker_v14", features_snapshot)`.
2. **Action Log**: Alice scrolls past `i_10`, clicks `i_25` (socks), and buys it 2 minutes later.
3. **Real-Time Feature Update (Seconds)**: A streaming job (e.g., Kafka + Flink) appends `i_25` to Alice's recent-click list in Redis and adds `i_25` to her purchased filter—so on her very next refresh, she immediately stops seeing the exact same socks and starts seeing related accessories.
4. **Training Data Join (Hours/Daily)**: An offline pipeline joins impression logs with click/purchase logs using `request_id` to build labeled training rows (`i_25` = positive click + purchase; `i_10`, `i_40` = negative impressions) for tomorrow's model retrain.

## Key Takeaways

- **No single model does everything**: Retrieval optimizes for *speed and coverage*, fine ranking optimizes for *calibrated probabilities*, and re-ranking optimizes for *user experience and business constraints*.
- **State flows in a loop**: Today's serving logs become tomorrow's training labels—which is why clean logging and [leakage-free feature engineering](./evaluation-and-serving/feature-engineering-and-data) matter just as much as model architecture.
- **Next steps**: Dive into [Feature Engineering & Sampling](./evaluation-and-serving/feature-engineering-and-data), [Online Serving & ANN Search](./evaluation-and-serving/serving-architecture-and-ann), or run a complete mini version of this pipeline in [Hands-On Lab: Mini Multi-Stage Recommender](./practical-tutorials/hands-on-mini-recsys).
