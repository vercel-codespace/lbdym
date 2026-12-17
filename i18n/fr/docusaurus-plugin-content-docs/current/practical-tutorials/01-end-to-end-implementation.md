---
sidebar_position: 1
---

# Guide d'implémentation de bout en bout

Construire un système de recommandation en production commence rarement par le Deep Learning. Les équipes performantes font évoluer leur architecture par **phases mesurables**, en déployant rapidement une base fiable et en améliorant chaque étape uniquement lorsque le volume de données et les gains observés en test A/B justifient la complexité supplémentaire.

## Phase 0 : Définir les objectifs et instrumenter les données

Avant d'écrire la moindre ligne de code de modèle, mettez en place un suivi d'événements propre et une métrique métier directrice (*North-Star Metric*).

### 1. Définir des métriques claires

- **Métrique directrice (*North-Star Metric*)** : le résultat métier principal (par ex. GMV par utilisateur en e-commerce, temps de visionnage quotidien actif en vidéo, rétention à 7 jours dans les flux de contenu).
- **Métriques proxy en ligne** : indicateurs réactifs pour les tests A/B (CTR, CVR, taux de complétion, temps de consultation).
- **Métriques garde-fous** : latence (`P99 < 150 ms`), taux de réponses vides, taux de masquage/signalement et couverture du catalogue.

### 2. Journaliser les impressions ET les actions

Une erreur classique de débutant consiste à ne journaliser que les clics. Sans **journaux d'impressions** (ce qui a été affiché, dans quel ordre et par quelle version du modèle), il est impossible de générer de vrais exemples négatifs ou de mesurer le CTR avec exactitude.

```json
{
  "request_id": "req_9f8a7c",
  "user_id": "u_10492",
  "scene": "home_feed",
  "timestamp": 1734400215,
  "context": {
    "device": "ios",
    "network": "5g",
    "city": "shanghai"
  },
  "impressions": [
    {"item_id": "i_8821", "position": 1, "recall_source": "item_cf", "score": 0.84},
    {"item_id": "i_3304", "position": 2, "recall_source": "two_tower", "score": 0.79}
  ]
}
```

Effectuez la jointure entre les journaux d'impressions et les journaux d'actions (`click`, `dwell_ms`, `add_to_cart`, `purchase`, `skip`) sur `(request_id, user_id, item_id)` afin de constituer des jeux d'entraînement non biaisés.

## Phase 1 : Déployer un MVP rapide et fiable (Semaines 1–3)

Objectif : un pipeline de serving de bout en bout, un framework de tests A/B et un gain mesurable par rapport à un tri aléatoire ou chronologique.

```text
Requête utilisateur ──► API Gateway ──► Service Reco
                                          ├── Récupération : Popularité + ItemCF (Redis)
                                          ├── Filtrage : Déjà vus / Rupture de stock (Redis)
                                          └── Classement : Heuristique pondérée / LightGBM
```

1. **Traitement hors ligne (quotidien / horaire)** :
   - Calculer les éléments tendance/populaires par catégorie et par région (solution de repli pour les utilisateurs froids).
   - Calculer les listes de similarité **ItemCF** (`item_id -> top 100 éléments similaires`) et les écrire dans Redis.
2. **Service en ligne** :
   - Récupérer depuis Redis les 20 derniers éléments avec lesquels l'utilisateur a interagi.
   - Rechercher les éléments similaires, agréger les scores, filtrer les éléments déjà vus et appliquer une diversification simple par catégorie.
3. **Tests A/B** :
   - Hacher `user_id + experiment_salt` de manière déterministe pour répartir le trafic entre les groupes Contrôle et Traitement.
   - Vérifier la fiabilité de la journalisation par un **test A/A** (deux variantes identiques doivent afficher un écart de métriques proche de 0 %).

## Phase 2 : Récupération multi-canaux et classement ML (Mois 1–3)

Une fois que les journaux d'interactions s'accumulent (plusieurs millions d'événements), faites évoluer séparément la récupération et le classement :

### 1. Récupération multi-canaux

Combinez en parallèle des canaux de récupération complémentaires (chacun retournant 100 à 300 éléments) :

- **Récupération collaborative** : embeddings ItemCF / Swing / ALS.
- **Récupération neuronale** : modèle Two-Tower indexé dans FAISS ou Milvus (recherche ANN).
- **Récupération de contenu et de fraîcheur** : appariement par tags/catégories et éléments récents à forte dynamique pour le démarrage à froid.

### 2. Feature Store et service de classement

Garantissez la cohérence des caractéristiques entre l'entraînement hors ligne et le serving en ligne (la **dérive entraînement-serving** est la première cause silencieuse de perte de précision en RecSys) :

| Groupe de caractéristiques | Exemples | Stockage typique | Cadence de mise à jour |
| --- | --- | --- | --- |
| **Profil utilisateur** | Tranche d'âge, niveau d'activité, catégories favorites | Redis / DynamoDB | Quotidienne / Horaire |
| **Comportement temps réel** | 50 derniers ID cliqués, *skips* récents | Redis / État Flink | Quelques secondes |
| **Caractéristiques élément** | Prix, catégorie, CTR historique sur 7 j, embedding | Redis / Feature Store | Minutes / Horaire |
| **Caractéristiques contextuelles** | Appareil, OS, heure de la journée, réseau | Charge utile de requête | Par requête |

Commencez le classement fin avec **LightGBM / XGBoost** (rapide à entraîner, base tabulaire très solide) avant de passer à **DeepFM / DCN-v2 / DIN** lorsque la cardinalité des ID creux et les signaux séquentiels deviennent importants.

### Squelette minimal de serving en ligne (Python)

```python
async def recommend(user_id: str, scene: str, top_k: int = 20) -> list[str]:
    # 1. Récupérer l'état et l'historique temps réel de l'utilisateur
    user_ctx = await feature_store.get_user_features(user_id)
    seen_items = await feature_store.get_seen_items(user_id)

    # 2. Récupération multi-canaux en parallèle
    candidates = await merge_recall_channels(
        item_cf_recall(user_ctx["recent_clicks"], limit=150),
        two_tower_ann_recall(user_ctx["embedding"], limit=150),
        fresh_content_recall(user_ctx["preferred_tags"], limit=50),
    )

    # 3. Filtrer les éléments invalides, déjà vus ou indisponibles
    valid_candidates = [
        item for item in candidates
        if item.id not in seen_items and item.is_available
    ]

    # 4. Classement fin (inférence du modèle par batch)
    features = await feature_store.build_ranking_features(user_ctx, valid_candidates)
    preds = await ranking_model.predict_batch(features)  # retourne pCTR, pCVR, etc.

    # 5. Fusion du score métier + reclassement pour la diversité
    scored = [
        (item, fuse_score(pred))
        for item, pred in zip(valid_candidates, preds)
    ]
    return rerank_with_mmr_and_rules(scored, top_k=top_k)
```

## Phase 3 : Streaming temps réel et itération continue

À grande échelle, passez de pipelines batch quotidiens à des boucles de rétroaction quasi temps réel :

- **Pipeline de caractéristiques en streaming** (Kafka → Flink → Redis) : mettez à jour les séquences comportementales utilisateur et les compteurs de clics élément en quelques secondes.
- **Entraînement en ligne / incrémental** : rafraîchissez les poids du modèle de classement toutes les heures (ou en continu) afin de capter les tendances émergentes et les ventes flash.
- **Optimisation multi-tâches et *listwise*** : passez d'un CTR mono-tâche à un classement multi-tâches MMoE/PLE et à un reclassement sensible au contexte.

## Pièges courants en production

- **Dérive entraînement-serving (*Training–Serving Skew*)** : journalisez systématiquement des instantanés des caractéristiques en ligne au moment du serving et entraînez directement sur ces caractéristiques journalisées dès que possible.
- **Fuite de données (*Data Leakage*)** : n'utilisez jamais de statistiques futures (par ex. le CTR global d'un élément sur 30 jours calculé sur la période de test) comme caractéristiques d'entraînement ; utilisez toujours des jointures temporelles strictes (*point-in-time joins*).
- **Boucles de rétroaction et effondrement vers la popularité** : réservez une tranche dédiée de 2 % à 5 % du trafic d'exploration aux éléments récents et de longue traîne.

## Références

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
