---
sidebar_position: 1
---

# Evaluation Metrics

Did the recommendations help Alice find something she wanted? If the goal is discovery, a click on a new product is one clue. If the goal is sales, we might count purchases instead.

## Check two recommendations by hand

An **offline test** replays the past. Pick a cutoff date and use only the information available then to make recommendations. Set aside the following week's clicks for checking the results.

1. With the two-point category bonus in [Alice's exercise](../first-recommendations), we recommend **energy gel** first and **Lite shoes** second.
2. In the following week, Alice clicks **energy gel**, a **GPS watch** and a **water vest**. For this test, we call those three products *relevant*.
3. Only the gel appears in both lists. That's **one hit**.

**K** is how many recommendations we check, starting from the top. Here K is 2.

| Question | Metric | Alice's result |
| --- | --- | --- |
| How many of our two picks were hits? | Precision@2 | 1 out of 2 = 50% |
| How many of her three later clicks did we predict? | Recall@2 | 1 out of 3 ≈ 33% |

**What if we swap the shoes and the gel?** Both fractions stay the same. But if Alice only looks at the first item, she'll miss the gel. Metrics like NDCG and MRR give more credit for an early hit.

To compare two methods, repeat the test for many people using the same cutoff, catalog and K. Compare their average scores with a simple starting point, such as recommending the most popular products from before the cutoff.

## Offline Retrieval & Top-K Ranking Metrics

### Precision@K and Recall@K

For user `u`, `L_K` contains the first K distinct recommendations and `G_u` contains the relevant items set aside for testing. `|L_K ∩ G_u|` counts the hits. At the retrieval stage, Recall@K tells us how many relevant items made the shortlist and still have a chance to be ranked.

```text
Precision@K = |L_K ∩ G_u| / K
Recall@K    = |L_K ∩ G_u| / |G_u|
```

### NDCG@K (Normalized Discounted Cumulative Gain)

**NDCG@K** gives more weight to relevant items near the top. In Alice's test, `rel_r` is 1 for a hit at position `r` and 0 for a miss. You can also give a purchase a higher grade than a click.

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

`IDCG@K` is the best possible score for the same relevant items. Dividing by it gives an ideal list a score of 1 when there is at least one relevant item.

### MRR (Mean Reciprocal Rank)

**MRR** averages the reciprocal of the first hit's position across the users in `U`. For Alice the gel contributes 1 in first place or 1/2 in second place. A list with no hit contributes 0.

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

This is useful when the goal is to find one good match quickly.

## Offline CTR / Calibration Metrics

If a model predicts a 20% chance of a click, do about 20 of every 100 items with that prediction get clicked? That's a question of **calibration**. A model can put items in a good order and still overestimate their chances.

- **AUC (ROC-AUC)** measures how often a randomly chosen clicked item scores above a randomly chosen unclicked item among those shown. Ties count as half.
- **GAUC (Group AUC)** averages AUC across users who have both clicks and misses, often weighting by the number of items shown. It compares items within each user's history.
- **Log loss (binary cross-entropy)** penalizes confident mistakes especially heavily. Lower is better. To inspect calibration directly, compare predicted and observed click rates in groups of similar predictions.

## Beyond-Accuracy Metrics

A list of five similar shoes might score well yet leave little room for discovery.

- **Catalog coverage** measures the share of the catalog recommended to at least one person.
- **Intra-list diversity (ILD)** measures how different items in a list are, averaged over pairs.
- **Novelty and long-tail exposure** track how often users see unfamiliar or less popular items.

## Online A/B Testing

Alice can only click products she encounters. If the old system rarely showed watches, the logs may understate interest in them. This is **exposure bias**.

An **A/B test** randomly assigns some users to the current system and others to the new one. Choose a goal in advance, such as the share of users who buy something within a week. Compare the groups and check whether the difference could plausibly arise by chance.

- Track short-term signals such as the share of displayed items that get a click (click-through rate, or CTR), conversion rate and time spent.
- Check whether people return, hide recommendations or unsubscribe over time.
- Monitor slow responses, errors and computing cost per thousand requests.

Try the [Python lab](../practical-tutorials/hands-on-mini-recsys) to see how changing the fourth recommendation affects Recall@4 and NDCG@4.

## References

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
