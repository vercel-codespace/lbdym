---
sidebar_position: 4
---

# Flux d'actualités et sociaux

Les agrégateurs d'actualités (tels que Google News ou Toutiao) et les flux sociaux (tels que X, LinkedIn ou Reddit) conjuguent **sensibilité temporelle extrême**, **contexte textuel et social riche**, ainsi que **contraintes éditoriales et de diversité strictes**.

## Caractéristiques propres aux flux d'actualités et sociaux

1. **Demi-vie très courte des éléments** : une actualité de dernière minute ou une publication tendance atteint son pic en quelques heures et devient obsolète en 24 à 48 heures. Les embeddings d'ID collaboratifs seuls ne convergent pas assez vite avant l'expiration de l'article.
2. **Signaux du graphe social** : sur les réseaux sociaux, *qui* a publié, aimé ou republié un contenu est souvent tout aussi prédictif que le contenu lui-même.
3. **Risques de piège à clics et de bulle de filtres** : optimiser le CTR seul récompense les titres sensationnalistes et polarise les flux, ce qui nuit à la confiance et à la rétention à long terme.

## Conception pratique du système

### 1. Récupération hybride combinant fraîcheur, contenu et graphe social

| Canal de récupération | Mécanisme | Rôle dans le flux |
| --- | --- | --- |
| **Récupération par contenu / sémantique** | Encodeur texte pré-entraîné (titre + corps + entités) → recherche ANN | Sert immédiatement les articles tout juste publiés sans aucun clic |
| **Récupération par graphe social / d'abonnements** | Publications des auteurs suivis + engagements d'amis à 2 sauts | Pertinence sociale à forte confiance |
| **Actualités chaudes / tendances locales** | Score de vélocité avec décroissance temporelle par région et thème | Garantit de ne jamais manquer une actualité majeure |
| **Récupération collaborative** | ItemCF / Two-Tower sur fenêtre récente (interactions des dernières 24–72 h) | Capture les affinités transversales entre thématiques |

### 2. Scoring à décroissance temporelle et caractéristiques de fraîcheur

Incluez toujours des caractéristiques explicites d'âge de l'élément (`age_hours`, `log(1 + age_minutes)`) dans le modèle de classement **et** appliquez une décroissance contrôlée selon la récence au moment du scoring :

```text
freshness_factor(age) = 1 / (1 + age_hours / half_life)^p
```

- Les actualités de dernière minute utilisent une `half_life` courte (par ex. 4 à 12 heures).
- Les essais de fond ou articles techniques utilisent une `half_life` plus longue (par ex. 3 à 7 jours).

### 3. Lutter contre le piège à clics grâce au temps de lecture et aux signaux de qualité

Au lieu d'optimiser la probabilité brute de clic (`pCTR`), combinez les clics avec des signaux de **consommation significative** :

- **Clic effectif (lecture prolongée)** : définir une étiquette positive uniquement lorsque `click = 1 ET dwell_time > seuil` (ajusté selon la longueur en mots de l'article).
- **Qualité d'engagement** : prédire `pBookmark`, `pShare`, `pComment`, et pénaliser `pBounce` (clic suivi d'un retour immédiat en moins de 3 secondes).
- **Score d'autorité de la source** : intégrer la fiabilité de l'éditeur et des classifieurs de qualité de contenu pour rétrograder les fermes à contenus médiocres.

### 4. Bandits contextuels pour l'exploration des actualités fraîches

Pour les articles récents comptant peu d'impressions, les **bandits contextuels** (tels que LinUCB ou Thompson Sampling) équilibrent dynamiquement l'exploitation d'articles au CTR déjà confirmé et l'exploration de nouveaux articles sur des segments d'utilisateurs ciblés — permettant de promouvoir les contenus performants quelques minutes seulement après publication.

### 5. Regroupement d'articles et diversité du flux

Lorsqu'un événement majeur survient, 30 médias publient des articles quasi identiques. Avant l'affichage final :

- **Regroupement des doublons proches (*Story Clustering*)** : regrouper les articles présentant une forte similarité d'embeddings sémantiques en un seul cluster d'événement et n'afficher que le représentant de meilleure qualité (ou une carte repliée « Couverture complète »).
- **Diversité des thèmes et des points de vue** : appliquer **MMR** ou des plafonds par thématique sur fenêtre glissante afin que les 10 premiers emplacements couvrent plusieurs centres d'intérêt (par ex. Tech, Finance, Sport, Actualités locales) au lieu de répéter un seul sujet.

## Références

- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). *WWW 2010*.
- Wu, C., Wu, F., An, M., et al. (2019). [NPA: Neural News Recommendation with Personalized Attention](https://arxiv.org/abs/1907.05559). *KDD 2019*.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *ACM SIGIR 1998*.
