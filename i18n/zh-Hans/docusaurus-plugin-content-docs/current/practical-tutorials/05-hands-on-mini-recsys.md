---
sidebar_position: 5
---

# 动手实验：用 Python 实现迷你多阶段推荐系统

在[第一次做推荐](../first-recommendations)时，你给 Alice 选了两件商品。这次商店有 **4 个推荐位**，商品更多，还多了一位顾客的点击记录。打分时也会考虑价格和每件商品的点击率，所以顺序可能会变。

只需安装 **Python 3**。第一次运行时，试着比较输出的第 2 行和第 3 行。如果商店想避免同时推荐两双相似的跑鞋，哪件商品会排到第四位？

## 脚本做了什么

1. **多路召回**（ItemCF 协同召回 + 同类目内容召回）
2. **特征构造**（召回分、类目匹配、平滑物品热度、价格亲和度）
3. **精排打分**（线性/逻辑回归打分函数）
4. **MMR 重排**（在相关性与类目/品牌多样性之间权衡）
5. **离线评估**（`Recall@K` 与 `NDCG@K`）

将代码保存为 `mini_recsys.py`，执行 `python3 mini_recsys.py` 即可运行。

## 完整可运行代码

```python
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. 模拟物品库与历史交互日志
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

# 各用户的历史点击记录（训练集）
USER_HISTORY = {
    "alice": ["shoe_pro", "trail_socks"],
    "bob":   ["shoe_pro", "shoe_lite", "water_vest", "energy_gel"],
    "carol": ["shoe_pro", "trail_socks", "gps_watch", "energy_gel"],
    "dave":  ["shoe_lite", "shoe_road", "water_vest"],
    "erin":  ["yoga_mat", "dumbbell_set"],
}

# 留出作为测试集的 Alice 未来真实点击（仅用于离线评估）
ALICE_GROUND_TRUTH = {"water_vest", "energy_gel", "gps_watch"}


# ---------------------------------------------------------------------------
# 2. 阶段 1：多路召回（ItemCF + 内容召回）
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

    # 通道 A：ItemCF 协同召回
    for hist_item in seen:
        for cand, s in item_sim.get(hist_item, {}).items():
            if cand not in seen:
                scores[cand] += s

    # 通道 B：内容 / 同类目召回
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    for item_id, meta in ITEMS.items():
        if item_id not in seen and meta["cat"] in liked_cats:
            scores[item_id] += 0.25

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked[:max_candidates])


# ---------------------------------------------------------------------------
# 3. 阶段 2：特征抽取与精排打分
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

        # 用手动设定的权重计算逻辑回归分数 sigmoid(w^T x + b)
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
# 4. 阶段 3：多样性重排（MMR）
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
# 5. 离线评估（Recall@K 与 NDCG@K）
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

## 预期输出

```text
1) Retrieved candidates: {'energy_gel': 1.316, 'gps_watch': 1.284, 'shoe_lite': 0.658, 'water_vest': 0.408, 'shoe_road': 0.25}
2) Fine-ranked Top-4:   [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('shoe_road', 0.499)]
3) MMR Re-ranked Top-4: [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('water_vest', 0.482)]
4) Metrics (Raw Rank): Recall@4=0.667, NDCG@4=0.765
   Metrics (MMR):      Recall@4=1.000, NDCG@4=0.967
```

## 运行结果观察要点

1. **多路召回互补协同**：注意 `shoe_road` 是通过*内容召回*（与 Alice 点击过的商品同属 `shoes` 类目）进入候选池的，而 `energy_gel`、`gps_watch` 和 `water_vest` 则是通过 *ItemCF*（由兴趣相近的跑者 Bob 与 Carol 共同点击）被召回的。
2. **怎么看排序分数。** 我们手动设定各项权重，把召回分、贝叶斯平滑后的点击率、类目匹配度和价格相似度合并成一个分数。脚本输出的 `p_click` 是介于 0 和 1 之间的排序分数。能量胶以 `0.807` 分排在第一位。单凭这个分数，无法断定 Alice 有 80.7% 的概率点击它。
3. **MMR 重排为何有效**：重排之前，`shoe_road`（`0.499`）凭借 Alice 对 `shoes` 类目的匹配加成险胜 `water_vest`（`0.482`）抢占了第 4 坑位，导致 Top-4 中塞进了两双鞋（`Recall@4 = 0.667`、`NDCG@4 = 0.765`）。启用 MMR（`lam = 0.7`）后，冗余的第二双鞋被相似度惩罚机制替换成了 `water_vest`，将 `Recall@4` 提升至 `1.000`，`NDCG@4` 提升至 `0.967`。

## 如何将该实验演进为真实生产项目

| 迷你实验组件 | 生产级升级路径 |
| --- | --- |
| 内存字典 `ITEMS` 与 `USER_HISTORY` | 在线特征存储（Redis）+ 离线数据仓库（Parquet / BigQuery / Hive） |
| 字典版 `ItemCF` + 类目遍历 | 多路并行召回：ItemCF + [双塔模型 + FAISS HNSW](../evaluation-and-serving/serving-architecture-and-ann) + 热门/新品召回 |
| 手调逻辑回归权重 | LightGBM / XGBoost 基线 → 基于曝光日志训练的 [DeepFM / DCN / DIN](../deep-learning/ctr-ranking) |
| 6 物品上的贪心 MMR | MMR / DPP + 品牌/创作者打散频控 + 冷启动探索坑位 |
| 单用户 `ALICE_GROUND_TRUTH` | 面向数千用户的按时间切分离线评测（`Recall@50`、`GAUC`、`NDCG@10`）+ 在线 A/B 实验 |
