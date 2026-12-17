---
sidebar_position: 1
---

# Collaborative Filtering

**Collaborative Filtering (CF)** makes predictions based purely on historical user–item interactions, without requiring explicit item metadata. The core assumption is that users who agreed in the past will agree in the future, and items interacted with by similar users are related.

## Neighborhood-Based Methods

Neighborhood methods compute similarities directly from the user–item interaction matrix `R`, where `R[u, i]` represents user `u`'s feedback on item `i`.

### User-Based CF (UserCF)

UserCF finds users whose interaction histories resemble the target user `u`, then recommends items liked by those neighbors that `u` has not seen yet.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]  /  Σ_{v ∈ N(u)} |sim(u, v)|
```

- **Strengths**: Surfaces serendipitous, socially aligned items (well suited for news or social feeds).
- **Limitations**: User similarity matrices scale poorly when the number of users is much larger than the number of items (`|U| >> |I|`), and individual user tastes shift rapidly.

### Item-Based CF (ItemCF)

ItemCF computes similarity between pairs of items based on overlapping users, then recommends items similar to what the target user already interacted with.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j) · R[u, j]  /  Σ_{j ∈ H(u)} |sim(i, j)|
```

where `H(u)` is the set of items in user `u`'s history.

- **Strengths**: Item relationships are more stable over time than user preferences, making offline precomputation and online lookup fast and explainable ("Because you watched X").
- **Limitations**: Tends to favor popular items and can narrow recommendations around a user's existing niche.

## Common Similarity Metrics

| Metric | Formula | Best Used For |
| --- | --- | --- |
| **Cosine Similarity** | `dot(a, b) / (‖a‖ · ‖b‖)` | Implicit feedback vectors or TF-IDF style weights |
| **Pearson Correlation** | Cosine on mean-centered ratings | Explicit star ratings (corrects for harsh vs. generous raters) |
| **Jaccard Similarity** | `\|A ∩ B\| / \|A ∪ B\|` | Binary interaction sets (clicked / not clicked) |
| **IUF-Weighted Cosine** | Down-weights active users by `1 / log(1 + \|H(u)\|)` | Reducing noise from super-active users or bots |

### Handling Popularity Bias (ItemCF-IUF)

Naive ItemCF over-connects blockbuster items because almost every user interacts with them. Two standard fixes are:

1. **Penalize active users (Inverse User Frequency)**: A shared interaction from a user who clicked 5,000 items carries less signal than one from a user who clicked 10 items.
2. **Normalize by item popularity**: Dividing co-occurrence by `sqrt(|U(i)| · |U(j)|)` prevents popular items from dominating every neighbor list.

## Minimal Python Example (ItemCF)

```python
from collections import defaultdict
import math


def build_item_similarity(user_histories: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    item_users = defaultdict(int)
    co_counts = defaultdict(lambda: defaultdict(float))

    for items in user_histories.values():
        # IUF penalty for very active users
        weight = 1.0 / math.log(1.0 + len(items))
        for i in items:
            item_users[i] += 1
            for j in items:
                if i == j:
                    continue
                co_counts[i][j] += weight

    sim = defaultdict(dict)
    for i, neighbors in co_counts.items():
        for j, score in neighbors.items():
            sim[i][j] = score / math.sqrt(item_users[i] * item_users[j])
    return sim
```

## Key Limitations

- **Data Sparsity**: Real interaction matrices are often >99.9% empty, making direct overlaps rare for long-tail items.
- **Cold Start**: New users or new items with zero interactions cannot be matched through pure CF.
- **Scalability**: Computing exact all-pairs similarity is expensive; production systems use inverted indices, sampling, or embedding-based retrieval.

## References

- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). *WWW 2001*.
- Linden, G., Smith, B., & York, J. (2003). [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344). *IEEE Internet Computing*, 7(1), 76–80.
