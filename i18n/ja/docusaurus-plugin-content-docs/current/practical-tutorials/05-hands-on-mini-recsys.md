---
sidebar_position: 5
---

# ハンズオンラボ：Pythonで作るミニ多段階推薦システム

[初めての推薦](../first-recommendations)では、アリスに勧める商品を2つ選びました。今度は **4つの枠** があり、商品数が増え、もう1人分のクリック履歴も加わります。価格や各商品がクリックされる頻度も点数に反映するので、順位が変わることがあります。

必要なのは **Python 3** だけです。初めて実行するときは、出力の2行目と3行目を比べてみましょう。似たシューズを2足並べないようにすると、どの商品が4位に入るでしょうか。

## スクリプトの処理の流れ

1. **マルチチャネル候補生成**（ItemCF + カテゴリベース・コンテンツ候補生成）
2. **特徴量構築**（CFスコア、カテゴリ一致、平滑化アイテム人気度、価格帯親和性）
3. **精密ランキング**（線形／ロジスティック・スコアリング関数）
4. **MMRリランキング**（関連性とカテゴリ／ブランド多様性のバランス調整）
5. **オフライン評価**（`Recall@K` と `NDCG@K`）

`mini_recsys.py` として保存し、`python3 mini_recsys.py` を実行してみてください。

## 実行可能な完全コード

```python
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. トイカタログと過去のインタラクションログ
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

# ユーザーごとの過去クリック履歴（学習セット）
USER_HISTORY = {
    "alice": ["shoe_pro", "trail_socks"],
    "bob":   ["shoe_pro", "shoe_lite", "water_vest", "energy_gel"],
    "carol": ["shoe_pro", "trail_socks", "gps_watch", "energy_gel"],
    "dave":  ["shoe_lite", "shoe_road", "water_vest"],
    "erin":  ["yoga_mat", "dumbbell_set"],
}

# アリスのホールドアウト将来クリック（評価のみに使用）
ALICE_GROUND_TRUTH = {"water_vest", "energy_gel", "gps_watch"}


# ---------------------------------------------------------------------------
# 2. ステージ1：マルチチャネル候補生成（ItemCF + コンテンツ候補生成）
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

    # チャネルA：ItemCF
    for hist_item in seen:
        for cand, s in item_sim.get(hist_item, {}).items():
            if cand not in seen:
                scores[cand] += s

    # チャネルB：コンテンツ／同一カテゴリ候補生成
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    for item_id, meta in ITEMS.items():
        if item_id not in seen and meta["cat"] in liked_cats:
            scores[item_id] += 0.25

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked[:max_candidates])


# ---------------------------------------------------------------------------
# 3. ステージ2：特徴量抽出と精密ランキング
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

        # 手動で重みを決めたロジスティックスコア sigmoid(w^T x + b)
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
# 4. ステージ3：多様性リランキング（MMR）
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
# 5. オフライン評価（Recall@K & NDCG@K）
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

## 期待される出力

```text
1) Retrieved candidates: {'energy_gel': 1.316, 'gps_watch': 1.284, 'shoe_lite': 0.658, 'water_vest': 0.408, 'shoe_road': 0.25}
2) Fine-ranked Top-4:   [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('shoe_road', 0.499)]
3) MMR Re-ranked Top-4: [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('water_vest', 0.482)]
4) Metrics (Raw Rank): Recall@4=0.667, NDCG@4=0.765
   Metrics (MMR):      Recall@4=1.000, NDCG@4=0.967
```

## 実行時に注目すべきポイント

1. **マルチチャネルの相乗効果**：`shoe_road` は*コンテンツ候補生成*（アリスがクリックしたのと同じ `shoes` カテゴリ）経由で候補に入り、一方で `energy_gel`、`gps_watch`、`water_vest` は*ItemCF*（似たランナーであるボブとキャロルが共起クリックしたアイテム）経由で候補に入っている点に注目してください。
2. **スコアの読み方。** 候補生成時のスコア、ベイズ平滑化したクリック率、カテゴリの一致度、価格の近さを組み合わせる重みは手動で決めました。スクリプトは `p_click` を0から1の間の順位付け用スコアとして表示します。ジェルは `0.807` で1位です。この値だけからアリスがジェルをクリックする確率が80.7%だとは言えません。
3. **MMRが重要な理由**：リランキング前では、アリスの `shoes` カテゴリ一致が効いたことで `shoe_road`（`0.499`）が `water_vest`（`0.482`）をわずかに上回って4位に入り、Top-4にシューズが2足並んでしまいます（`Recall@4 = 0.667`、`NDCG@4 = 0.765`）。MMR（`lam = 0.7`）を適用すると、冗長な2足目のシューズにペナルティがかかって `water_vest` と入れ替わり、`Recall@4` が `1.000`、`NDCG@4` が `0.967` へと向上します。

## 実プロジェクトへ拡張するためのアップグレード指針

| 上記のトイ実装コンポーネント | 本番環境へのアップグレードパス |
| --- | --- |
| インメモリの `ITEMS`・`USER_HISTORY` 辞書 | オンライン特徴量ストア（Redis）+ オフラインデータウェアハウス（Parquet / BigQuery / Hive） |
| 辞書ベースの `ItemCF` + カテゴリループ | マルチチャネル候補生成：ItemCF + [ツータワー + FAISS HNSW](../evaluation-and-serving/serving-architecture-and-ann) + 新着／トレンド |
| 手動調整したロジスティック重み | LightGBM / XGBoost ベースライン → インプレッションログで学習した [DeepFM / DCN / DIN](../deep-learning/ctr-ranking) |
| 6アイテムに対する貪欲MMR | MMR / DPP + ブランド／クリエイター分散上限 + コールドスタート探索スロット |
| 単一ユーザーの `ALICE_GROUND_TRUTH` | 数千ユーザー規模の時系列分割評価（`Recall@50`、`GAUC`、`NDCG@10`）およびオンラインA/Bテスト |
