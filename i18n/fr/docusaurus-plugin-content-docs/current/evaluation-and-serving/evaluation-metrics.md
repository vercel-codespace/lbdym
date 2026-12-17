---
sidebar_position: 1
---

# Métriques d'évaluation

Évaluer un algorithme de recommandation nécessite de regarder au-delà d'un simple score de précision. Les métriques hors ligne guident l'itération rapide sur les modèles, tandis que les tests A/B en ligne valident l'impact réel sur les utilisateurs.

## Métriques hors ligne de récupération et de classement Top-K

Supposons que le système produise une liste ordonnée de recommandations Top-K `L_K` pour l'utilisateur `u`, et que `G_u` représente l'ensemble des éléments pertinents réservés (*held-out*) pour l'utilisateur `u`.

### Precision@K et Recall@K

- **Precision@K** : fraction des éléments recommandés dans le Top-K qui sont pertinents.
  ```text
  Precision@K = |L_K ∩ G_u| / K
  ```
- **Recall@K** : fraction de tous les éléments pertinents capturés dans la liste Top-K.
  ```text
  Recall@K = |L_K ∩ G_u| / |G_u|
  ```
  *Recall@K (souvent pour K = 50, 100 ou 500) est la principale métrique hors ligne pour l'étape de **récupération**.*

### NDCG@K (Normalized Discounted Cumulative Gain)

Precision et Recall ignorent **la position** à laquelle apparaissent les éléments pertinents dans la liste Top-K. **NDCG@K** récompense le placement des éléments les plus pertinents en tête de liste grâce à une décroissance logarithmique selon le rang :

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

où `IDCG@K` est le DCG@K maximal possible obtenu par un classement idéal.

### MRR (Mean Reciprocal Rank)

Mesure à quel point le **premier** élément pertinent apparaît tôt dans la liste classée :

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

Particulièrement utile pour les recommandations proches de la recherche, où trouver rapidement un résultat exact prime.

## Métriques hors ligne de CTR et de calibration

Pour les modèles de classement fin prédisant des probabilités (telles que le CTR ou le CVR) :

- **AUC (ROC-AUC)** : probabilité qu'une paire positive choisie aléatoirement reçoive un score supérieur à celui d'une paire négative choisie aléatoirement. Mesure la qualité globale de classement sur l'ensemble des requêtes.
- **GAUC (Group AUC)** : calcule l'AUC **par utilisateur** puis en fait une moyenne pondérée (par le nombre d'impressions ou de clics). Comme le classement s'opère *au sein* du flux d'un même utilisateur, **le GAUC est bien mieux corrélé au CTR en ligne que l'AUC global**.
- **LogLoss (Entropie croisée binaire)** : mesure la calibration des probabilités — cruciale lorsque le CTR prédit est multiplié par des enchères publicitaires (`eCPM = pCTR · enchère`) ou combiné entre plusieurs tâches.

## Métriques au-delà de la précision

Optimiser la pertinence seule finit souvent par faire converger les recommandations vers des éléments répétitifs et populaires. Suivez ces garde-fous en parallèle de la précision :

- **Couverture du catalogue (*Catalog Coverage*)** : pourcentage d'éléments uniques du catalogue recommandés à au moins un utilisateur.
- **Diversité intra-liste (*Intra-List Diversity*, ILD)** : dissimilarité moyenne par paires entre les éléments d'une même liste de recommandations.
- **Nouveauté / Exposition longue traîne** : fréquence à laquelle des éléments non populaires ou récents reçoivent des impressions.

## Tests A/B en ligne

Les métriques hors ligne souffrent du **biais d'exposition** (on n'observe des retours que sur les éléments que le modèle de production précédent a choisi d'afficher). Toute modification majeure doit être validée par un test A/B en ligne randomisé :

- **Engagement à court terme** : CTR, taux de conversion (CVR), temps moyen de consultation (*dwell time*), taux de complétion.
- **Santé à long terme** : utilisateurs actifs quotidiens/hebdomadaires (DAU/WAU), rétention utilisateur, revenu par utilisateur (ARPU), taux de désabonnement ou de masquage.
- **Garde-fous système** : latence P99, taux d'erreur et coût de calcul pour mille requêtes (budget QPS).

## Références

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
