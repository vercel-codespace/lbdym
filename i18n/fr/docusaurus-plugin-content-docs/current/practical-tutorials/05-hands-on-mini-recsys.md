---
sidebar_position: 5
---

# Atelier pratique : mini système de recommandation multi-étapes en Python

Dans [vos premières recommandations](../first-recommendations), vous avez choisi deux produits pour Alice. La boutique dispose maintenant de **quatre places**, d’un catalogue plus large et de l’historique de clics d’une personne supplémentaire. Le calcul du score tient aussi compte du prix et de la fréquence des clics sur chaque produit. L’ordre peut donc changer.

Seul **Python 3** est nécessaire. Au premier essai, comparez les lignes 2 et 3 du résultat. Quel produit prend la quatrième place quand la boutique cherche à éviter de proposer deux paires de chaussures similaires ?

## Ce que fait le script

1. **Récupération multi-canaux** (ItemCF + rappel de contenu par catégorie)
2. **Construction des caractéristiques** (score CF, correspondance de catégorie, popularité lissée de l'élément, affinité de prix)
3. **Classement fin** (fonction de scoring linéaire/logistique)
4. **Reclassement MMR** (arbitrage entre pertinence et diversité de catégorie/marque)
5. **Évaluation hors ligne** (`Recall@K` et `NDCG@K`)

Enregistrez-le sous `mini_recsys.py` puis exécutez `python3 mini_recsys.py`.

## Code exécutable complet

```python
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. Mini catalogue et journaux d'interactions historiques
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

# Clics historiques par utilisateur (jeu d'entraînement)
USER_HISTORY = {
    "alice": ["shoe_pro", "trail_socks"],
    "bob":   ["shoe_pro", "shoe_lite", "water_vest", "energy_gel"],
    "carol": ["shoe_pro", "trail_socks", "gps_watch", "energy_gel"],
    "dave":  ["shoe_lite", "shoe_road", "water_vest"],
    "erin":  ["yoga_mat", "dumbbell_set"],
}

# Clics futurs réservés pour Alice (utilisés uniquement pour l'évaluation)
ALICE_GROUND_TRUTH = {"water_vest", "energy_gel", "gps_watch"}


# ---------------------------------------------------------------------------
# 2. Étape 1 : Récupération multi-canaux (ItemCF + rappel de contenu)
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

    # Canal A : ItemCF
    for hist_item in seen:
        for cand, s in item_sim.get(hist_item, {}).items():
            if cand not in seen:
                scores[cand] += s

    # Canal B : Rappel de contenu / même catégorie
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    for item_id, meta in ITEMS.items():
        if item_id not in seen and meta["cat"] in liked_cats:
            scores[item_id] += 0.25

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked[:max_candidates])


# ---------------------------------------------------------------------------
# 3. Étape 2 : Extraction de caractéristiques et classement fin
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

        # Score logistique sigmoid(w^T x + b) avec des poids choisis à la main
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
# 4. Étape 3 : Reclassement pour la diversité (MMR)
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
# 5. Évaluation hors ligne (Recall@K et NDCG@K)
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

## Sortie attendue

```text
1) Retrieved candidates: {'energy_gel': 1.316, 'gps_watch': 1.284, 'shoe_lite': 0.658, 'water_vest': 0.408, 'shoe_road': 0.25}
2) Fine-ranked Top-4:   [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('shoe_road', 0.499)]
3) MMR Re-ranked Top-4: [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('water_vest', 0.482)]
4) Metrics (Raw Rank): Recall@4=0.667, NDCG@4=0.765
   Metrics (MMR):      Recall@4=1.000, NDCG@4=0.967
```

## Ce qu'il faut observer lors de l'exécution

1. **Synergie multi-canaux** : remarquez comment `shoe_road` entre via le *rappel de contenu* (même catégorie `shoes` que le clic d'Alice), tandis que `energy_gel`, `gps_watch` et `water_vest` entrent via *ItemCF* (co-cliqués par des coureurs similaires, Bob et Carol).
2. **Comment lire les scores.** Nous avons choisi les poids à la main pour combiner le score initial, le taux de clics avec lissage bayésien, la correspondance de catégorie et la proximité des prix. Le script affiche `p_click` comme un score entre 0 et 1. Le gel arrive en tête avec `0.807`. On ne peut pas en déduire qu’Alice a 80,7 % de chances de cliquer dessus.
3. **Pourquoi MMR compte** : avant reclassement, `shoe_road` (`0.499`) devance `water_vest` (`0.482`) pour la position n° 4 en raison de la correspondance avec la catégorie `shoes` d'Alice, ce qui place deux chaussures dans le Top-4 (`Recall@4 = 0.667`, `NDCG@4 = 0.765`). Après MMR (`lam = 0.7`), la seconde chaussure redondante est pénalisée et remplacée par `water_vest`, faisant passer `Recall@4` à `1.000` et `NDCG@4` à `0.967`.

## Comment faire évoluer cet atelier vers un projet réel

| Composant simplifié ci-dessus | Évolution vers la production |
| --- | --- |
| Dictionnaires en mémoire `ITEMS` et `USER_HISTORY` | Feature Store en ligne (Redis) + entrepôt de données hors ligne (Parquet / BigQuery / Hive) |
| `ItemCF` en dictionnaire + boucle de catégorie | Récupération multi-canaux : ItemCF + [Two-Tower + FAISS HNSW](../evaluation-and-serving/serving-architecture-and-ann) + Fraîcheur / Tendances |
| Poids logistiques réglés à la main | Base LightGBM / XGBoost → [DeepFM / DCN / DIN](../deep-learning/ctr-ranking) entraînés sur les impressions journalisées |
| MMR glouton sur 6 éléments | MMR / DPP + plafonds de dispersion marque/créateur + emplacements d'exploration démarrage à froid |
| `ALICE_GROUND_TRUTH` sur un seul utilisateur | Évaluation par découpage temporel sur des milliers d'utilisateurs avec `Recall@50`, `GAUC`, `NDCG@10` et tests A/B en ligne |
