---
sidebar_position: 2
---

# Démarrage à froid et reclassement

Même les modèles de récupération et de classement les plus performants se heurtent à deux défis récurrents en production : prendre de bonnes décisions lorsque les données historiques font défaut (**démarrage à froid**) et assembler une page finale cohérente (**reclassement**).

## Relever le défi du démarrage à froid

Le démarrage à froid (*cold start*) se présente sous deux formes distinctes :

### 1. Démarrage à froid des nouveaux utilisateurs

Un tout nouvel utilisateur ne possède aucun historique d'interactions. Les stratégies d'atténuation efficaces incluent :

- **Solutions de repli contextuelles et par popularité** : servir des éléments globalement populaires ou tendance segmentés par contexte grossier (pays, langue, appareil, heure de la journée, source de trafic).
- **Préférences d'onboarding** : inviter les nouveaux utilisateurs à choisir 3 à 5 thématiques ou créateurs lors de l'inscription afin d'initialiser un profil basé sur le contenu.
- **Boucles de rétroaction rapides en temps réel** : mettre à jour les caractéristiques de session en quelques secondes dès les tout premiers clics ou *skips* afin que le flux s'adapte au cours de la même visite.

### 2. Démarrage à froid des nouveaux éléments

Un article, une vidéo ou un produit fraîchement publié compte zéro clic, ce qui amène les modèles collaboratifs à l'ignorer indéfiniment.

- **Embeddings de contenu** : initialiser les représentations des éléments à partir d'encodeurs texte, image ou métadonnées (voir [Filtrage basé sur le contenu](../fundamentals/content-based)).
- **Trafic d'exploration garanti** : allouer un faible quota de trafic (par ex. 2 % à 5 % des impressions) pour tester les nouveaux éléments sur des cohortes ciblées et recueillir des signaux précoces d'engagement.
- **Exploration vs Exploitation (Bandits)** :
  - **Epsilon-Greedy** : avec une probabilité `ε`, insérer un élément d'exploration au lieu du meilleur choix glouton.
  - **UCB (*Upper Confidence Bound*)** : valoriser les éléments à forte incertitude : `score(i) = mean_reward(i) + c · sqrt(ln(N) / n_i)`.
  - **Thompson Sampling** : échantillonner les estimations de récompense depuis la distribution a posteriori de chaque élément (par ex. loi Bêta pour les clics) et retenir l'échantillon le plus élevé.

## Reclassement : des scores individuels aux listes optimales

Les modèles de classement fin scorent chaque candidat **indépendamment** (`score(u, i)`). Un simple tri sur le score brut peut dégrader l'expérience utilisateur — par exemple en affichant cinq produits quasi identiques ou quatre vidéos du même créateur à la suite.

L'étape de **reclassement (*Re-ranking*)** optimise conjointement **l'ensemble de la liste de sortie**.

### Maximal Marginal Relevance (MMR)

MMR sélectionne de manière gloutonne l'élément suivant en arbitrant entre pertinence et redondance par rapport aux éléments déjà retenus `S` :

```text
next_item = argmax_{i ∈ R \ S} [ λ · rel(u, i) - (1 - λ) · max_{j ∈ S} sim(i, j) ]
```

- `λ = 1.0` : tri purement par pertinence.
- `λ` plus faible : pénalité de diversité plus forte contre les éléments redondants.

### Determinantal Point Processes (DPP)

Les **DPP** modélisent mathématiquement à la fois la qualité des éléments et la diversité globale de l'ensemble via le déterminant d'une matrice noyau `L`, dont les entrées diagonales capturent la pertinence des éléments et les entrées hors diagonale leur similarité par paires. L'inférence MAP gloutonne pour DPP s'exécute suffisamment vite pour un reclassement Top-K en ligne (généralement `K ≤ 50`).

### Contraintes métier et produit pratiques

En plus de la diversité algorithmique, les modules de reclassement en production appliquent des règles déterministes :

- **Déduplication et filtrage des éléments déjà vus** : retirer les éléments déjà consultés, achetés ou rejetés par l'utilisateur (souvent à l'aide de filtres de Bloom ou d'ensembles Redis).
- **Règles de dispersion / régulation (*Scatter / Pacing*)** : limiter les éléments consécutifs issus du même auteur, de la même marque ou de la même catégorie (par ex. « au plus 1 élément par créateur dans toute fenêtre de 5 emplacements »).
- **Mélange d'emplacements (*Slot Blending*)** : fusionner les recommandations organiques avec les contenus sponsorisés, les choix éditoriaux ou les nouveaux éléments en démarrage à froid à des positions contrôlées.

## Références

- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). *WWW 2010*.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *ACM SIGIR 1998*.
- Chen, L., Zhang, G., & Zhou, E. (2018). [Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity](https://arxiv.org/abs/1709.05135). *NeurIPS 2018*.
