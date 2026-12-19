---
sidebar_position: 5
---

# Laboratorio Práctico: Mini Recomendador Multietapa en Python

En [tus primeras recomendaciones](../first-recommendations) elegiste dos productos para Alice. Ahora la tienda tiene **cuatro espacios**, un catálogo más amplio y el historial de clics de una persona más. La puntuación también tiene en cuenta el precio y la frecuencia con que la gente hace clic en cada producto, así que el orden puede cambiar.

Solo necesitas **Python 3**. La primera vez, compara las líneas 2 y 3 del resultado. ¿Qué producto ocupa el cuarto puesto cuando la tienda intenta evitar mostrar dos pares de zapatillas similares?

## Qué hace el programa

1. **Recuperación Multicanal** (ItemCF + Recuperación por Contenido de Categoría)
2. **Construcción de Características** (puntuación CF, coincidencia de categoría, popularidad suavizada del ítem, afinidad de precio)
3. **Ranking Fino** (función de puntuación lineal/logística)
4. **Re-ranking MMR** (equilibrando relevancia frente a diversidad de categoría/marca)
5. **Evaluación Offline** (`Recall@K` y `NDCG@K`)

Guárdalo como `mini_recsys.py` y ejecuta `python3 mini_recsys.py`.

## Código Completo Ejecutable

```python
import math
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. Catálogo de Ejemplo y Registros Históricos de Interacciones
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

# Clics históricos por usuario (conjunto de entrenamiento)
USER_HISTORY = {
    "alice": ["shoe_pro", "trail_socks"],
    "bob":   ["shoe_pro", "shoe_lite", "water_vest", "energy_gel"],
    "carol": ["shoe_pro", "trail_socks", "gps_watch", "energy_gel"],
    "dave":  ["shoe_lite", "shoe_road", "water_vest"],
    "erin":  ["yoga_mat", "dumbbell_set"],
}

# Clics futuros reservados para Alice (usados solo para evaluación)
ALICE_GROUND_TRUTH = {"water_vest", "energy_gel", "gps_watch"}


# ---------------------------------------------------------------------------
# 2. Etapa 1: Recuperación Multicanal (ItemCF + Recuperación por Contenido)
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

    # Canal A: ItemCF
    for hist_item in seen:
        for cand, s in item_sim.get(hist_item, {}).items():
            if cand not in seen:
                scores[cand] += s

    # Canal B: Recuperación por Contenido / Misma Categoría
    liked_cats = {ITEMS[i]["cat"] for i in seen}
    for item_id, meta in ITEMS.items():
        if item_id not in seen and meta["cat"] in liked_cats:
            scores[item_id] += 0.25

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked[:max_candidates])


# ---------------------------------------------------------------------------
# 3. Etapa 2: Extracción de Características y Ranking Fino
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

        # Puntuación logística sigmoid(w^T x + b) con pesos elegidos a mano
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
# 4. Etapa 3: Re-ranking por Diversidad (MMR)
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
# 5. Evaluación Offline (Recall@K y NDCG@K)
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

## Salida Esperada

```text
1) Retrieved candidates: {'energy_gel': 1.316, 'gps_watch': 1.284, 'shoe_lite': 0.658, 'water_vest': 0.408, 'shoe_road': 0.25}
2) Fine-ranked Top-4:   [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('shoe_road', 0.499)]
3) MMR Re-ranked Top-4: [('energy_gel', 0.807), ('gps_watch', 0.786), ('shoe_lite', 0.695), ('water_vest', 0.482)]
4) Metrics (Raw Rank): Recall@4=0.667, NDCG@4=0.765
   Metrics (MMR):      Recall@4=1.000, NDCG@4=0.967
```

## Qué Observar al Ejecutarlo

1. **Sinergia multicanal**: Observa cómo `shoe_road` entra a través de la *Recuperación por Contenido* (misma categoría `shoes` que el clic de Alice), mientras que `energy_gel`, `gps_watch` y `water_vest` entran mediante *ItemCF* (co-clicados por corredores similares como Bob y Carol).
2. **Cómo leer las puntuaciones.** Elegimos los pesos a mano para combinar la puntuación inicial, la tasa de clics con suavizado bayesiano, la coincidencia de categoría y la similitud de precios. El programa muestra `p_click` como una puntuación entre 0 y 1. El gel queda primero con `0.807`. De ahí no se deduce que Alice tenga un 80,7 % de probabilidades de hacer clic en él.
3. **Por qué importa MMR**: Antes del re-ranking, `shoe_road` (`0.499`) supera por poco a `water_vest` (`0.482`) por la posición #4 debido a la coincidencia con la categoría `shoes` de Alice, colocando dos zapatillas en el Top-4 (`Recall@4 = 0.667`, `NDCG@4 = 0.765`). Después de MMR (`lam = 0.7`), la segunda zapatilla redundante recibe penalización y es reemplazada por `water_vest`, elevando `Recall@4` a `1.000` y `NDCG@4` a `0.967`.

## Cómo Escalar Este Laboratorio a un Proyecto Real

| Componente de Ejemplo Arriba | Ruta de Evolución a Producción |
| --- | --- |
| Diccionarios en memoria `ITEMS` y `USER_HISTORY` | Feature Store online (Redis) + almacén de datos offline (Parquet / BigQuery / Hive) |
| Diccionario `ItemCF` + bucle de categorías | Recall multicanal: ItemCF + [Dos Torres + FAISS HNSW](../evaluation-and-serving/serving-architecture-and-ann) + Nuevos/Tendencias |
| Pesos logísticos ajustados a mano | Línea base LightGBM / XGBoost → [DeepFM / DCN / DIN](../deep-learning/ctr-ranking) entrenado sobre impresiones registradas |
| MMR voraz sobre 6 ítems | MMR / DPP + límites de dispersión por marca/creador + ranuras de exploración de arranque en frío |
| `ALICE_GROUND_TRUTH` de un solo usuario | Evaluación por división temporal sobre miles de usuarios con `Recall@50`, `GAUC`, `NDCG@10` y pruebas A/B online |
