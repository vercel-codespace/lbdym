---
sidebar_position: 1
---

# Collaborative Filtering

Why recommend energy gel to someone who clicked on running shoes? **Collaborative filtering (CF)** finds patterns in what people do. Here are four products from [Alice’s shopping example](../first-recommendations). A `1` marks a click. A dash means we have no click on record. Alice may never have seen the gel.

| Shopper | Pro shoes | Trail socks | Energy gel | GPS watch |
| --- | --- | --- | --- | --- |
| Alice | 1 | 1 | – | – |
| Bob | 1 | – | 1 | – |
| Carol | 1 | 1 | 1 | 1 |

- **Compare rows to find similar shoppers (UserCF).** Carol clicked both products Alice clicked. What else did Carol click? The gel and the watch are both candidates for Alice.
- **Compare columns to find related products (ItemCF).** Of the three people who clicked the Pro shoes, two also clicked the gel and only one clicked the watch. The gel has a stronger link to the shoes by this count.

These patterns work across product categories. What if nobody has clicked a new pair of shoes yet? [Content-based filtering](./content-based) can use the product description.

## How the scores work (optional)

The table is an **interaction matrix** `R`. In the formulas below, `R[u, i]` is 1 for a recorded click and 0 otherwise. Read `sim` as “how similar” and `Σ` as “add up.”

### User-Based CF (UserCF)

Find shoppers with histories similar to user `u`. These are the neighbors `N(u)`. For each neighbor `v` who clicked product `i`, add their similarity to `u`.

Count the products each neighbor has in common with Alice. Bob contributes 1 point and Carol contributes 2 to the gel, giving `1 + 2 = 3`. Only Carol contributes to the watch, giving `2`.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]
```

- **Strengths**: Surfaces serendipitous, socially aligned items (well suited for news or social feeds).
- **Limitations**: User similarity matrices scale poorly when the number of users is much larger than the number of items (`|U| >> |I|`), and individual user tastes shift rapidly.

### Item-Based CF (ItemCF)

Add the similarity between candidate `i` and each product `j` in the shopper’s click history `H(u)`.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j)
```

For example, counting shared shoppers gives the gel `2 + 1 = 3` points from the shoes and socks, and the watch `1 + 1 = 2`. The measures below adjust how much each match counts.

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
        if not items:
            continue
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
