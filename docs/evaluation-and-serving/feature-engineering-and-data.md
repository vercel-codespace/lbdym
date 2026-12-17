---
sidebar_position: 3
---

# Feature Engineering, Sampling & Leakage Prevention

In production recommendation systems, **better features and cleaner training data routinely outperform more complex model architectures**. A well-engineered LightGBM or DeepFM on clean, point-in-time features will almost always beat a sophisticated neural network trained on leaky or poorly sampled data.

## Feature Taxonomy for Ranking Models

Production rankers combine five main families of features:

| Feature Family | Concrete Examples | Storage / Refresh |
| --- | --- | --- |
| **User Profile** | `user_id`, country, language, account age, activity tier, historical category affinity | Offline daily + online cache |
| **Item Attributes** | `item_id`, category, brand/creator, price bucket, publish age, content embedding | Offline / nearline on item update |
| **Context** | Hour of day, day of week, device OS, network type, placement/scene (`home_feed`, `detail_page`) | Computed at request time |
| **Statistical / Aggregated** | Item 7-day CTR, item 24-hour impressions, creator avg completion rate, user 30-day click count | Sliding-window batch + streaming |
| **User–Item Cross & Sequence** | Has user clicked this category in last 7 days? User avg price vs. item price ratio; last `N` clicked item IDs | Real-time join at serving time |

### Practical Feature Preprocessing Tips

- **Bucketing Continuous Features**: Raw numbers like `price = 49.99` or `item_age_hours = 312` have heavy-tailed distributions. Apply `log1p(x)` normalization and quantile bucketing (e.g., 20 equal-frequency bins) so neural networks learn smooth representations.
- **Smoothed CTR / Rates**: A brand-new item with `1 click / 1 impression = 100% CTR` will mislead the model. Use Bayesian (Laplace) smoothing:
  ```text
  smoothed_CTR = (clicks + α · global_CTR) / (impressions + α)
  ```
  where `α` is a prior strength (e.g., `α = 20`).
- **Missing-Value & Rare-ID Handling**: Map unseen or low-frequency IDs (e.g., appearing fewer than 5 times in training) to a dedicated `<UNK>` bucket or hash buckets so the model generalizes cleanly to cold items.

## Constructing Training Samples & Negative Sampling

### 1. Ranking Samples (From Impression Logs)

For fine ranking (CTR/CVR), training labels come directly from **impressed items**:
- **Positive (`y = 1`)**: Shown to the user and clicked (or purchased / watched past threshold).
- **Negative (`y = 0`)**: Shown to the user and *not* clicked.

> **Important**: Only count an item as a negative impression if the user actually scrolled past or saw it (viewable impression). Treating unviewed items at position #50 as negatives injects massive label noise.

### 2. Retrieval Samples (Choosing Negatives Carefully)

Retrieval models must distinguish relevant items from the entire catalog of millions, not just previously impressed items.

| Strategy | How It Works | Pros & Cons |
| --- | --- | --- |
| **Random Uniform Negatives** | Sample random items from catalog | Easy to implement, but too "easy" (shoes vs. diapers) |
| **In-Batch Negatives** | Other users' positives in the same mini-batch | Very fast, but oversamples popular items—requires **logQ popularity correction** |
| **Hard Negatives** | Impressed-but-unclicked items, or high-scoring ANN items from an earlier epoch | Sharpens decision boundaries; mix ~10%–20% hard negatives with easy negatives to avoid false negatives |

### 3. Delayed Feedback (Conversions)

Clicks happen within seconds, but purchases or subscriptions can happen hours or days later. If you train on today's logs immediately, items that *will* convert tomorrow are mislabeled as `y = 0`. Practical mitigations:
- Wait for a fixed attribution window (e.g., 24h) for offline CVR training, **or**
- Use importance weighting / delayed-feedback loss (e.g., ES-DFM) for streaming CVR updates.

## Preventing Data Leakage & Train–Serve Skew

Data leakage makes offline AUC look artificially high (e.g., `0.95`) while online performance collapses. Watch for these four classic traps:

### Trap 1: Random Train/Test Split

Splitting interactions randomly lets the model peek at a user's future clicks to predict their past clicks.

- **Fix**: Always use a **time-based split**—for example, train on days `1..21`, validate on day `22`, test on day `23`.

### Trap 2: Future Feature Leakage (Non-Point-in-Time Joins)

If you join Tuesday's click logs with an item's *weekly total CTR* computed across Monday–Sunday, the feature already contains Tuesday's label!

- **Fix**: Enforce **point-in-time (as-of) joins**. Every feature for an event at timestamp `t` must only aggregate data strictly before `t`.

```python
# Conceptual point-in-time feature join (strictly before event_time)
def get_item_ctr_before(item_events, item_id, event_time, window_sec=86400):
    clicks = 0
    impressions = 0
    for ev in item_events[item_id]:
        if event_time - window_sec <= ev["ts"] < event_time:
            impressions += 1
            clicks += ev["clicked"]
    return (clicks + 20 * 0.05) / (impressions + 20)
```

### Trap 3: Train–Serve Feature Skew

Offline SQL computes `7d_clicks` differently from the online Flink/Redis job (different timezone, missing default value, or stale batch overwrite).

- **Fix**: **Log features at serving time** (snapshot the exact feature vector used during online inference) and train directly on those logged snapshots whenever storage permits.

### Trap 4: Target Leakage via Post-Click Features

Accidentally including features that only exist *after* a click (such as `dwell_time`, `checkout_step`, or `order_status`) inside a CTR model.

- **Fix**: Maintain a strict schema review separating **pre-request features** (allowed as model inputs) from **post-impression labels** (allowed only as targets or future-event aggregates).

## Checklist Before Training Any New Model

- [ ] Train/validation/test sets are split strictly by timestamp.
- [ ] All aggregated stats (CTR, counts, averages) use only events before the impression timestamp.
- [ ] Unviewed items are excluded from ranking negative samples.
- [ ] Feature computation matches between offline training and online serving (or uses logged feature snapshots).
- [ ] Cold/unseen IDs and missing numeric features have explicit, tested fallback values.

## References

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Yang, J., et al. (2020). [Mixed Negative Sampling for Learning Two-Tower Neural Networks in Recommendations](https://doi.org/10.1145/3366424.3386195). *WWW 2020*.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). *ACM KDD 2014*.
