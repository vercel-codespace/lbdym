---
sidebar_position: 5
---

# 핸즈온 실습: Python으로 구현하는 미니 다단계 추천 시스템

[첫 추천 만들기](../first-recommendations)에서는 Alice에게 추천할 상품 두 개를 골랐습니다. 이번에는 추천할 자리가 **네 개**로 늘고 상품 수도 많아졌습니다. 한 사람의 클릭 기록도 더해졌습니다. 점수를 매길 때 가격과 각 상품의 클릭 빈도도 고려하므로 순위가 달라질 수 있습니다.

**Python 3**만 있으면 됩니다. 처음 실행할 때는 출력 결과의 두 번째 줄과 세 번째 줄을 비교해 보세요. 비슷한 러닝화 두 켤레를 함께 보여 주지 않으려면 어떤 상품이 4위에 오를까요?

## 스크립트의 작동 순서

1. **다중 채널 리트리벌** (ItemCF + 카테고리 콘텐츠 리콜)
2. **피처 구성** (CF 점수, 카테고리 일치 여부, 스무딩된 아이템 인기도, 가격 선호도)
3. **정밀 랭킹** (선형/로지스틱 점수 함수)
4. **MMR 리랭킹** (관련성과 카테고리/브랜드 다양성 사이의 균형 조정)
5. **오프라인 평가** (`Recall@K` 및 `NDCG@K`)

아래 코드를 `mini_recsys.py`로 저장한 뒤 `python3 mini_recsys.py`로 실행해 보세요.

## 실행 가능한 전체 코드

```python
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. 예제 카탈로그 및 과거 상호작용 로그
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

# 사용자별 과거 클릭 이력 (학습 세트)
USER_HISTORY = {
    "alice": ["shoe_pro", "trail_socks"],
    "bob":   ["shoe_pro", "shoe_lite", "water_vest", "energy_gel"],
    "carol": ["shoe_pro", "trail_socks", "gps_watch", "energy_gel"],
    "dave":  ["shoe_lite", "shoe_road", "water_vest"],
    "erin":  ["yoga_mat", "dumbbell_set"],
}

# Alice의 보류된 미래 클릭 (평가 전용)
ALICE_GROUND_TRUTH = {"water_vest", "energy_gel", "gps_watch"}


# ---------------------------------------------------------------------------
# 2. 1단계: 다중 채널 리트리벌 (ItemCF + 콘텐츠 리콜)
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

    # 채널 A: ItemCF
    for hist_item in seen:
        for cand, s in item_sim.get(hist_item, {}).items():
            if cand not in seen:
                scores[cand] += s

    # 채널 B: 콘텐츠 / 동일 카테고리 리콜
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    for item_id, meta in ITEMS.items():
        if item_id not in seen and meta["cat"] in liked_cats:
            scores[item_id] += 0.25

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked[:max_candidates])


# ---------------------------------------------------------------------------
# 3. 2단계: 피처 추출 및 정밀 랭킹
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

        # 직접 정한 가중치로 계산하는 로지스틱 점수 sigmoid(w^T x + b)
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
# 4. 3단계: 다양성 리랭킹 (MMR)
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
# 5. 오프라인 평가 (Recall@K 및 NDCG@K)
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

## 예상 출력

```text
1) Retrieved candidates: {'energy_gel': 1.316, 'gps_watch': 1.284, 'shoe_lite': 0.658, 'water_vest': 0.408, 'shoe_road': 0.25}
2) Fine-ranked Top-4:   [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('shoe_road', 0.499)]
3) MMR Re-ranked Top-4: [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('water_vest', 0.482)]
4) Metrics (Raw Rank): Recall@4=0.667, NDCG@4=0.765
   Metrics (MMR):      Recall@4=1.000, NDCG@4=0.967
```

## 실행 시 주목할 포인트

1. **다중 채널 시너지**: `shoe_road`는 Alice가 클릭한 `shoes` 카테고리와 일치하는 *콘텐츠 리콜*을 통해 유입되는 반면, `energy_gel`, `gps_watch`, `water_vest`는 비슷한 러너인 Bob과 Carol이 함께 클릭한 *ItemCF*를 통해 유입됩니다.
2. **순위 점수 읽기.** 후보를 찾을 때 매긴 점수, 베이지안 스무딩을 적용한 클릭률, 카테고리 일치 여부, 가격 유사도를 결합하는 가중치는 직접 정했습니다. 스크립트는 `p_click`을 0과 1 사이의 순위 점수로 출력합니다. 에너지 젤은 `0.807`점으로 1위입니다. 이 점수만으로 Alice가 젤을 클릭할 확률이 80.7%라고 말할 수는 없습니다.
3. **MMR이 중요한 이유**: 리랭킹 전에는 Alice의 `shoes` 카테고리 일치 점수 덕분에 `shoe_road`(`0.499`)가 `water_vest`(`0.482`)를 근소하게 앞서 4번 슬롯을 차지하면서 Top-4에 신발이 두 개나 들어가게 됩니다(`Recall@4 = 0.667`, `NDCG@4 = 0.765`). 반면 MMR(`lam = 0.7`)을 적용하면 중복되는 두 번째 신발에 패널티가 부과되어 `water_vest`로 교체되며, `Recall@4`는 `1.000`, `NDCG@4`는 `0.967`로 상승합니다.

## 실제 프로젝트로 확장하는 방법

| 위 예제의 미니 구성 요소 | 프로덕션 업그레이드 경로 |
| --- | --- |
| 인메모리 `ITEMS` 및 `USER_HISTORY` 딕셔너리 | 온라인 피처 스토어(Redis) + 오프라인 데이터 웨어하우스(Parquet / BigQuery / Hive) |
| 딕셔너리 기반 `ItemCF` + 카테고리 루프 | 다중 채널 리콜: ItemCF + [투타워 + FAISS HNSW](../evaluation-and-serving/serving-architecture-and-ann) + 신규/트렌딩 리콜 |
| 수동 설정한 로지스틱 가중치 | LightGBM / XGBoost 베이스라인 → 노출 로그로 학습한 [DeepFM / DCN / DIN](../deep-learning/ctr-ranking) |
| 6개 아이템 대상 탐욕적 MMR | MMR / DPP + 브랜드/크리에이터 분산 상한 + 콜드 스타트 탐색 슬롯 |
| 단일 사용자 `ALICE_GROUND_TRUTH` | 수천 명 이상의 사용자 대상 시간 기반 분할 평가 (`Recall@50`, `GAUC`, `NDCG@10`) 및 온라인 A/B 테스트 |
