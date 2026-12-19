---
sidebar_position: 1
---

# Métriques d'évaluation

Les recommandations ont-elles aidé Alice à trouver ce qu’elle cherchait ? Il faut d’abord décider ce qui compte comme une réussite. Si le but est de faire découvrir des produits, un clic sur un nouvel article donne un indice. Si le but est de vendre, on peut compter les achats.

## Évaluer deux recommandations à la main

Une **évaluation hors ligne** rejoue une situation passée. Choisissez une date et utilisez uniquement les informations disponibles à cette date pour établir les recommandations. Gardez les clics de la semaine suivante pour vérifier le résultat.

1. Dans [l’exercice d’Alice](../first-recommendations), avec deux points de bonus pour la catégorie, on propose d’abord un **gel énergétique**, puis des **chaussures Lite**.
2. La semaine suivante, Alice clique sur le **gel énergétique**, une **montre GPS** et un **gilet d’hydratation**. Pour ce test, ces trois articles sont *pertinents*.
3. Seul le gel figure dans les deux listes. On a donc **une bonne prédiction**.

**K** désigne le nombre de recommandations examinées à partir du début de la liste. Ici, K vaut 2.

| Question | Mesure | Résultat pour Alice |
| --- | --- | --- |
| Combien de nos deux recommandations étaient pertinentes ? | Précision (Precision@2) | 1 sur 2 = 50 % |
| Combien des trois articles sur lesquels Alice a cliqué avions-nous recommandés ? | Rappel (Recall@2) | 1 sur 3 ≈ 33 % |

**Et si on inverse les chaussures et le gel ?** Les deux fractions restent identiques. Mais si Alice ne regarde que le premier article, elle passera à côté du gel. Des mesures comme le NDCG et le MRR donnent plus de points aux bonnes prédictions en tête de liste.

Pour comparer deux méthodes, répétez le test sur de nombreux utilisateurs en gardant la même date, le même catalogue et la même valeur de K. Comme point de comparaison, calculez le score moyen obtenu en recommandant les produits les plus populaires à la date choisie.

## Métriques hors ligne de récupération et de classement Top-K

### Precision@K et Recall@K

Pour l’utilisateur `u`, `L_K` contient les K premiers articles distincts proposés et `G_u` les articles pertinents réservés pour le test. `|L_K ∩ G_u|` compte les bonnes prédictions. Lors de la sélection des candidats, Recall@K indique quelle part des articles pertinents a été retenue pour le classement.

```text
Precision@K = |L_K ∩ G_u| / K
Recall@K    = |L_K ∩ G_u| / |G_u|
```

### NDCG@K (Normalized Discounted Cumulative Gain)

Le **NDCG@K** donne plus de poids aux articles pertinents placés en tête. Dans le cas d’Alice, `rel_r` vaut 1 si l’article au rang `r` est pertinent et 0 sinon. On peut aussi donner plus de points à un achat qu’à un clic.

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

`IDCG@K` est la meilleure valeur de DCG@K possible pour ces articles pertinents. S’il y a au moins un article pertinent, diviser le score de la liste idéale par cette valeur donne 1.

### MRR (Mean Reciprocal Rank)

Le **MRR** est la moyenne, sur les utilisateurs de `U`, de l’inverse du rang du premier article pertinent. Pour Alice, le gel rapporte 1 en première position et 1/2 en deuxième position. Une liste sans article pertinent rapporte 0.

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

Cette mesure est utile quand on souhaite trouver rapidement un seul bon résultat.

## Métriques hors ligne de CTR et de calibration

Sur 100 articles affichés pour lesquels le modèle prédit une probabilité de clic de 20 %, environ 20 reçoivent-ils un clic ? C’est la question de la **calibration**. Un modèle peut bien classer les articles tout en surestimant leurs chances de recevoir un clic.

- L’**AUC (ROC-AUC)** compare deux articles affichés tirés au hasard, l’un ayant reçu un clic et l’autre aucun. Elle mesure la fréquence à laquelle le premier obtient le meilleur score. Les égalités comptent pour moitié.
- Le **GAUC (Group AUC)** calcule l’AUC pour chaque utilisateur ayant des affichages avec et sans clic, puis en fait la moyenne, souvent pondérée par le nombre d’affichages. On compare ainsi les articles vus par une même personne.
- La **perte logarithmique (LogLoss ou entropie croisée binaire)** pénalise surtout les erreurs commises avec une forte confiance. Plus elle est faible, mieux c’est. Pour vérifier directement la calibration, regroupez les prédictions proches et comparez les taux de clics prévus aux taux observés.

## Métriques au-delà de la précision

Une liste de cinq paires de chaussures similaires peut obtenir un bon score tout en laissant peu de place à la découverte.

- La **couverture du catalogue** mesure la part des articles recommandés à au moins une personne.
- La **diversité au sein d’une liste (ILD)** mesure la différence moyenne entre les paires d’articles d’une même liste.
- La **nouveauté et l’exposition de la longue traîne** indiquent à quelle fréquence les utilisateurs voient des articles qui leur sont inconnus ou qui sont peu populaires.

## Tests A/B en ligne

Alice ne peut cliquer que sur les produits qu’elle voit. Si l’ancien système présentait rarement des montres, son historique risque de sous-estimer son intérêt pour elles. C’est le **biais d’exposition**.

Un **test A/B** répartit les utilisateurs au hasard entre le système actuel et le nouveau. Fixez à l’avance un objectif, par exemple la proportion de personnes qui effectuent un achat en une semaine. Comparez les groupes et vérifiez si le hasard pourrait expliquer l’écart.

- À court terme, suivez la proportion d’affichages qui mènent à un clic (taux de clics ou CTR), le taux de conversion et le temps passé.
- À plus long terme, vérifiez si les utilisateurs reviennent, masquent des recommandations ou se désabonnent.
- Surveillez les lenteurs, les erreurs et le coût de calcul pour mille requêtes.

Essayez [l’exercice en Python](../practical-tutorials/hands-on-mini-recsys) pour voir comment le remplacement de la quatrième recommandation modifie Recall@4 et NDCG@4.

## Références

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
