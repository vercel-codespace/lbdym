---
sidebar_position: 5
---

# Hands-On Lab: Mini Multi-Stage Recommender in Python

In [your first recommendations](../first-recommendations), you chose two products for Alice. Here the shop has **four spots**, a larger catalog and one more shopper’s click history. The scoring rule also considers price and how often people click each product, so the order can change.

You only need **Python 3**. On your first run, compare lines 2 and 3 of the output. Which product takes fourth place when the shop tries to avoid showing two similar pairs of shoes?

## What the script does

1. **Multi-Channel Retrieval** (ItemCF + Category Content Recall)
2. **Feature Construction** (CF score, category match, smoothed item popularity, price affinity)
3. **Fine Ranking** (Linear/Logistic scoring function)
4. **MMR Re-ranking** (Balancing relevance against category/brand diversity)
5. **Offline Evaluation** (`Recall@K` and `NDCG@K`)

Save it as `mini_recsys.py` and run `python3 mini_recsys.py`.

## Complete Runnable Code

```python
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. Toy Catalog & Historical Interaction Logs
# ---------------------------------------------------------------------------
ITEMS = {
    "shoe_pro":     {"cat": "shoes",     "brand": "A", "price": 160, "clicks": 45, "imps": 400},
    "shoe_lite":    {"cat": "shoes",     "brand": "A", "price": 130, "clicks": 40, "imps": 380},
    "shoe_road":    {"cat": "shoes",     "brand": "B", "price": 140, "clicks": 32, "imps": 350},
    "trail_socks":  {"cat": "socks",     "brand": "B", "price":  22, "clicks": 30, "imps": 300},
    "gps_watch":    {"cat": "wearables", "brand": "C", "price": 240, "clicks": 25, "imps": 320},
    "energy_gel":   {"cat": "nutrition", "brand": "D", "price":  18, "clicks": 18, "imps": 220},
    "water_vest":   {"cat": "gear",      "brand": "C", "price":  95, "clicks": 22, "imps": 260},
    "yoga_mat":     {"cat": "fitness",   "brand": "E", "price":  45, "clicks": 35, "imps": 400},
    "dumbbell_set": {"cat": "fitness",   "brand": "E", "price": 110, "clicks": 20, "imps": 280},
}

# Historical clicks per user (training set)
USER_HISTORY = {
    "alice": ["shoe_pro", "trail_socks"],
    "bob":   ["shoe_pro", "shoe_lite", "water_vest", "energy_gel"],
    "carol": ["shoe_pro", "trail_socks", "gps_watch", "energy_gel"],
    "dave":  ["shoe_lite", "shoe_road", "water_vest"],
    "erin":  ["yoga_mat", "dumbbell_set"],
}

# Held-out future clicks for Alice (used only for evaluation)
ALICE_GROUND_TRUTH = {"water_vest", "energy_gel", "gps_watch"}


# ---------------------------------------------------------------------------
# 2. Stage 1: Multi-Channel Retrieval (ItemCF + Content Recall)
# ---------------------------------------------------------------------------
def build_itemcf_similarity(user_history):
    co_counts = defaultdict(lambda: defaultdict(int))
    item_counts = defaultdict(int)
    for items in user_history.values():
        unique_items = list(set(items))
        for i in unique_items:
            item_counts[i] += 1
            for j in unique_items:
                if i != j:
                    co_counts[i][j] += 1

    sim = defaultdict(dict)
    for i, neighbors in co_counts.items():
        for j, c_ij in neighbors.items():
            sim[i][j] = c_ij / math.sqrt(item_counts[i] * item_counts[j])
    return sim


def retrieve_candidates(user_id, user_history, item_sim, max_candidates=6):
    seen = set(user_history[user_id])
    scores = defaultdict(float)

    # Channel A: ItemCF
    for hist_item in seen:
        for cand, s in item_sim.get(hist_item, {}).items():
            if cand not in seen:
                scores[cand] += s

    # Channel B: Content / Same-Category Recall
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    for item_id, meta in ITEMS.items():
        if item_id not in seen and meta["cat"] in liked_cats:
            scores[item_id] += 0.25

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked[:max_candidates])


# ---------------------------------------------------------------------------
# 3. Stage 2: Feature Extraction & Fine Ranking
# ---------------------------------------------------------------------------
def smoothed_ctr(item_id, alpha=20.0, prior=0.08):
    meta = ITEMS[item_id]
    return (meta["clicks"] + alpha * prior) / (meta["imps"] + alpha)


def rank_candidates(user_id, candidates, user_history):
    seen = user_history[user_id]
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    avg_price = sum(ITEMS[i]["price"] for i in seen) / len(seen)

    scored = []
    for item_id, recall_score in candidates.items():
        meta = ITEMS[item_id]
        f_recall = recall_score
        f_ctr = smoothed_ctr(item_id)
        f_cat_match = 1.0 if meta["cat"] in liked_cats else 0.0
        f_price_sim = 1.0 / (1.0 + abs(meta["price"] - avg_price) / 100.0)

        # Logistic score sigmoid(w^T x + b) with hand-picked weights
        logit = (
            1.8 * f_recall
            + 6.0 * f_ctr
            + 0.4 * f_cat_match
            + 0.3 * f_price_sim
            - 1.6
        )
        p_click = 1.0 / (1.0 + math.exp(-logit))
        scored.append((item_id, p_click))

    return sorted(scored, key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
# 4. Stage 3: Diversity Re-ranking (MMR)
# ---------------------------------------------------------------------------
def item_content_similarity(i, j):
    sim = 0.0
    if ITEMS[i]["cat"] == ITEMS[j]["cat"]:
        sim += 0.7
    if ITEMS[i]["brand"] == ITEMS[j]["brand"]:
        sim += 0.3
    return sim


def mmr_rerank(ranked_items, k=4, lam=0.7):
    selected = []
    remaining = list(ranked_items)

    while remaining and len(selected) < k:
        best_idx = 0
        best_mmr = -1e9
        for idx, (item_id, rel) in enumerate(remaining):
            max_sim = max(
                (item_content_similarity(item_id, s_id) for s_id, _ in selected),
                default=0.0,
            )
            mmr_score = lam * rel - (1.0 - lam) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected.append(remaining.pop(best_idx))
    return selected


# ---------------------------------------------------------------------------
# 5. Offline Evaluation (Recall@K & NDCG@K)
# ---------------------------------------------------------------------------
def evaluate_topk(rec_ids, ground_truth, k=4):
    top_k = rec_ids[:k]
    hits = [1 if item in ground_truth else 0 for item in top_k]
    recall = sum(hits) / len(ground_truth)
    dcg = sum(h / math.log2(rank + 2) for rank, h in enumerate(hits))
    ideal_hits = [1] * min(k, len(ground_truth))
    idcg = sum(h / math.log2(rank + 2) for rank, h in enumerate(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return recall, ndcg


if __name__ == "__main__":
    item_sim = build_itemcf_similarity(USER_HISTORY)
    candidates = retrieve_candidates("alice", USER_HISTORY, item_sim)
    ranked = rank_candidates("alice", candidates, USER_HISTORY)
    reranked = mmr_rerank(ranked, k=4, lam=0.7)

    print("1) Retrieved candidates:", {i: round(s, 3) for i, s in candidates.items()})
    print("2) Fine-ranked Top-4:  ", [(i, round(s, 3)) for i, s in ranked[:4]])
    print("3) MMR Re-ranked Top-4:", [(i, round(s, 3)) for i, s in reranked])

    rec_raw, ndcg_raw = evaluate_topk([i for i, _ in ranked], ALICE_GROUND_TRUTH, k=4)
    rec_mmr, ndcg_mmr = evaluate_topk([i for i, _ in reranked], ALICE_GROUND_TRUTH, k=4)
    print(f"4) Metrics (Raw Rank): Recall@4={rec_raw:.3f}, NDCG@4={ndcg_raw:.3f}")
    print(f"   Metrics (MMR):      Recall@4={rec_mmr:.3f}, NDCG@4={ndcg_mmr:.3f}")
```

## Expected Output

```text
1) Retrieved candidates: {'energy_gel': 1.316, 'gps_watch': 1.284, 'shoe_lite': 0.658, 'water_vest': 0.408, 'shoe_road': 0.25}
2) Fine-ranked Top-4:   [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('shoe_road', 0.499)]
3) MMR Re-ranked Top-4: [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('water_vest', 0.482)]
4) Metrics (Raw Rank): Recall@4=0.667, NDCG@4=0.765
   Metrics (MMR):      Recall@4=1.000, NDCG@4=0.967
```

## What to Observe When You Run It

1. **Multi-channel synergy**: Notice how `shoe_road` enters through *Content Recall* (same `shoes` category as Alice's click), while `energy_gel`, `gps_watch`, and `water_vest` enter through *ItemCF* (co-clicked by similar runners Bob and Carol).
2. **Read the ranking scores.** We chose the weights by hand to combine the retrieval score, click-through rate with Bayesian smoothing, category match and price similarity. The script prints `p_click` as a score between 0 and 1. A score of `0.807` puts the gel first. It doesn’t tell us that Alice has an 80.7% chance of clicking it.
3. **Why MMR matters**: Before re-ranking, `shoe_road` (`0.499`) edges out `water_vest` (`0.482`) for slot #4 because of Alice's `shoes` category match, putting two shoes in Top-4 (`Recall@4 = 0.667`, `NDCG@4 = 0.765`). After MMR (`lam = 0.7`), the redundant second shoe is penalized and replaced by `water_vest`, raising `Recall@4` to `1.000` and `NDCG@4` to `0.967`.

## How to Extend This Lab to a Real Project

| Toy Component Above | Production Upgrade Path |
| --- | --- |
| In-memory `ITEMS` & `USER_HISTORY` dicts | Online Feature Store (Redis) + offline data warehouse (Parquet / BigQuery / Hive) |
| Dictionary `ItemCF` + category loop | Multi-channel recall: ItemCF + [Two-Tower + FAISS HNSW](../evaluation-and-serving/serving-architecture-and-ann) + Fresh/Trending |
| Hand-tuned logistic weights | LightGBM / XGBoost baseline → [DeepFM / DCN / DIN](../deep-learning/ctr-ranking) trained on logged impressions |
| Greedy MMR over 6 items | MMR / DPP + brand/creator scatter caps + cold-start exploration slots |
| Single-user `ALICE_GROUND_TRUTH` | Time-split evaluation across thousands of users with `Recall@50`, `GAUC`, `NDCG@10`, and online A/B tests |
