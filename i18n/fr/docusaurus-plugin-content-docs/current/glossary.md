---
sidebar_position: 6
---

# Glossaire des termes

## Premiers repères

Retrouvez ces notions dans [l’exercice d’Alice](./first-recommendations).

| Terme | Exemple en boutique |
| --- | --- |
| Utilisateur | La personne qui reçoit les recommandations, ici Alice. |
| Article et catalogue | Une montre GPS est un article. L’ensemble des articles forme le catalogue. |
| Interaction | Une action sur un article, comme le clic d’Alice sur les chaussettes de trail. |
| Caractéristique | Une information utile pour une prédiction, comme la catégorie ou le prix des chaussures. |
| Candidat | Un article qu’on envisage de recommander. La montre est l’un des quatre candidats. |
| Score | Un nombre qui sert à classer les candidats. Le gel obtient 3 points grâce aux clics en commun. |
| Top-K | Les K premiers articles du classement. Sans bonus, le Top-2 se compose du gel et de la montre. |
| Modèle et entraînement | Un modèle prédit un résultat, comme un clic. Pendant l’entraînement, il apprend le poids de chaque indice à partir d’exemples passés. |

## Pipeline et architecture de serving

- **Récupération (*Retrieval / Recall / Candidate Generation*)** : première étape d'un entonnoir de recommandation qui réduit rapidement des millions d'éléments du catalogue à quelques centaines de candidats pertinents sous des contraintes strictes de latence. Voir [Récupération Two-Tower](./deep-learning/two-tower-retrieval).
- **Pré-classement (*Coarse Ranking / Pre-Ranking*)** : étape légère optionnelle située entre la récupération et le classement fin, qui élague les résultats de la récupération multi-canaux (par ex. 2 000 → 200) à l'aide de modèles rapides avant d'invoquer des réseaux de neurones lourds.
- Le **classement fin** utilise des informations détaillées sur chaque candidat et sur l’utilisateur pour estimer [la probabilité d’un clic](./deep-learning/ctr-ranking) ou le temps de visionnage attendu.
- **Reclassement (*Re-ranking*)** : étape finale qui optimise conjointement **l'ensemble de la liste de sortie** plutôt que de scorer les éléments indépendamment — en appliquant la diversité (MMR/DPP), la déduplication, la dispersion par auteur/catégorie et les règles métier. Voir [Démarrage à froid et reclassement](./evaluation-and-serving/cold-start-and-reranking).
- **ANN (*Approximate Nearest Neighbor*)** : algorithmes de recherche vectorielle approchée (tels que **HNSW** et **IVF-PQ**, implémentés dans FAISS ou Milvus) qui trouvent en quelques millisecondes les embeddings d'éléments les plus proches sans parcourir tout le catalogue.
- **Feature Store** : couche centralisée de stockage et de serving (combinant souvent des entrepôts hors ligne et des bases en ligne à faible latence comme Redis) qui fournit des caractéristiques utilisateur, élément et temps réel cohérentes aussi bien pour l'entraînement que pour l'inférence en ligne.
- **Dérive entraînement-serving (*Training–Serving Skew*)** : écart entre la manière dont les caractéristiques sont calculées lors de l'entraînement hors ligne et lors du serving en ligne, provoquant souvent une forte chute des métriques entre hors ligne et en ligne.
- **Jointure temporelle stricte (*Point-in-Time Join*)** : jointure de caractéristiques historiques sur un événement d'entraînement en utilisant uniquement les valeurs de caractéristiques qui existaient *strictement avant* l'horodatage de l'événement, afin d'éviter toute fuite de données.

## Données, retours et biais

- **Retour explicite (*Explicit Feedback*)** : notes ou préférences directement exprimées par l'utilisateur (par ex. 1 à 5 étoiles, pouce levé/baissé). Grande clarté, mais très forte parcimonie.
- **Retour implicite (*Implicit Feedback*)** : signaux comportementaux passifs (clics, vues, temps de consultation, ajouts au panier, achats, *skips*). Abondants mais bruités — l'absence de clic n'implique pas toujours un rejet.
- Une **impression** correspond à l’affichage d’un article à une position donnée sur l’écran. Alice peut le faire défiler sans le remarquer. L’absence de clic en dit donc peu sur ses goûts.
- **Négatif difficile (*Hard Negative*)** : exemple négatif d'entraînement qui ressemble superficiellement aux éléments positifs (par ex. un élément vu mais ignoré par l'utilisateur, ou issu de la même catégorie) et contraint le modèle à apprendre des frontières de décision plus nettes.
- **Négatifs dans le batch (*In-Batch Negatives*)** : technique d'entraînement pour les modèles Two-Tower où les éléments positifs des autres utilisateurs du même mini-batch sont réutilisés comme échantillons négatifs, évitant un calcul softmax coûteux sur l'ensemble du catalogue.
- **Correction LogQ** : soustraction de `log(P(item))` aux logits d'entraînement lors de l'échantillonnage de négatifs dans le batch afin d'éviter que les éléments populaires ne soient excessivement pénalisés en tant que négatifs.
- **Parcimonie des données (*Data Sparsity*)** : situation dans laquelle les utilisateurs n'interagissent qu'avec une infime fraction de tous les éléments disponibles (matrices d'interaction souvent vides à plus de 99,9 %), rendant les chevauchements directs rares.
- **Démarrage à froid (*Cold Start*)** : défi consistant à produire de bonnes recommandations pour de tout nouveaux utilisateurs (sans historique) ou de tout nouveaux éléments (sans aucune interaction). Voir [Démarrage à froid et reclassement](./evaluation-and-serving/cold-start-and-reranking).
- **Biais d'exposition (*Exposure Bias*)** : biais de rétroaction dû au fait que l'on n'observe les réactions des utilisateurs que sur les éléments que le système de recommandation précédent a choisi d'afficher.
- **Biais de sélection d'échantillon (*Sample Selection Bias*, SSB)** : décalage de distribution entre l'entraînement et le serving — par exemple, entraîner un modèle CVR uniquement sur les éléments cliqués tout en l'utilisant en production sur l'ensemble des éléments affichés.
- **Biais de durée (*Duration Bias*)** : dans les flux vidéo, tendance des modèles de temps de visionnage brut à favoriser systématiquement les vidéos plus longues au détriment de vidéos plus courtes mais plus engageantes.
- **Fuite de données / de caractéristiques (*Data / Feature Leakage*)** : inclusion accidentelle d'informations futures (signaux enregistrés après l'événement cible) dans les caractéristiques d'entraînement, produisant des métriques hors ligne artificiellement gonflées qui s'effondrent en production.

## Algorithmes et concepts de modélisation

- **Filtrage collaboratif (*Collaborative Filtering*, CF)** : prédiction des préférences uniquement à partir des schémas d'interaction utilisateur–élément, sans métadonnées sur les éléments. Inclut **UserCF** (utilisateurs similaires) et **ItemCF** (éléments similaires). Voir [Filtrage collaboratif](./fundamentals/collaborative-filtering).
- **IUF (*Inverse User Frequency*)** : pénalité de pondération (`1 / log(1 + |H(u)|)`) qui réduit le poids des utilisateurs hyperactifs afin que leurs clics bruités ne faussent pas les scores de similarité entre éléments.
- **Embedding (Facteur latent)** : vecteur numérique dense de faible dimension représentant un utilisateur, un élément ou une caractéristique catégorielle de sorte que les entités sémantiquement ou comportementalement proches se situent à proximité dans l'espace vectoriel.
- **Factorisation matricielle (*Matrix Factorization*, MF)** : décomposition d'une matrice creuse d'interactions utilisateur–élément en matrices d'embeddings utilisateur et élément de faible rang via **SGD**, **ALS** (*Alternating Least Squares*) ou **BPR** (*Bayesian Personalized Ranking*). Voir [Factorisation matricielle](./fundamentals/matrix-factorization).
- **Two-Tower (*Dual Encoder*)** : modèle neuronal de récupération composé de deux sous-réseaux distincts (Utilisateur et Élément) qui n'interagissent que par un produit scalaire ou une similarité cosinus finale, permettant l'indexation ANN hors ligne.
- **Croisement de caractéristiques (*Feature Crossing*)** : combinaison de deux caractéristiques ou plus (par ex. `appareil × heure × catégorie`) pour capturer des signaux d'interaction non linéaires. Automatisé par des modèles comme **FM**, **DeepFM** et **DCN**.
- **Attention ciblée (*Target Attention*, DIN)** : calcul de poids d'attention dynamiques sur la séquence comportementale historique d'un utilisateur conditionnée par l'élément candidat courant, afin que seules les actions passées pertinentes s'activent. Voir [Recommandation séquentielle](./deep-learning/sequential-recommendation).
- **Apprentissage multi-tâches (*Multi-Task Learning*, MTL)** : entraînement d'un seul réseau pour prédire simultanément plusieurs objectifs (par ex. `pCTR`, `pCVR`, `pLike`, temps de visionnage) à l'aide d'architectures comme **MMoE**, **PLE** ou **ESMM**.
- **Bandit contextuel (*Contextual Bandit*)** : algorithmes d'apprentissage en ligne (tels que **LinUCB** et **Thompson Sampling**) qui équilibrent *exploitation* (afficher les valeurs sûres connues) et *exploration* (tester des éléments incertains ou nouveaux) en fonction du contexte utilisateur.
- **MMR (*Maximal Marginal Relevance*)** : algorithme glouton de reclassement qui sélectionne l'élément suivant en équilibrant la pertinence pour l'utilisateur et la similarité (redondance) avec les éléments déjà sélectionnés.
- **DPP (*Determinantal Point Process*)** : modèle probabiliste qui utilise les déterminants d'une matrice noyau pour sélectionner un sous-ensemble d'éléments à la fois de haute qualité et globalement diversifiés.
- **D2Q (*Duration-Deconfounded Quantile*)** : méthode de débiaisage de la prédiction du temps de visionnage vidéo consistant à regrouper les vidéos par tranche de durée et à prédire les quantiles de temps de visionnage au sein de chaque tranche plutôt que les secondes brutes.

## Métriques et KPI métier

- **CTR (*Click-Through Rate*)** : `Clics / Impressions`. Mesure la fréquence à laquelle les éléments affichés attirent des clics.
- **CVR (*Conversion Rate*)** : `Conversions / Clics`. Mesure la fréquence à laquelle les éléments cliqués mènent à un achat ou à une action cible.
- **CTCVR (*Click-Through & Conversion Rate*)** : `Conversions / Impressions = CTR × CVR`. Taux de conversion de bout en bout, de l'impression à l'achat.
- **GMV (*Gross Merchandise Value*)** : valeur monétaire totale des ventes réalisées sur une plateforme e-commerce au cours d'une période donnée.
- **eCPM (*Effective Cost Per Mille*)** : revenu attendu pour 1 000 impressions publicitaires (`eCPM = pCTR × enchère × 1000` pour les publicités au CPC).
- **Temps de consultation (*Dwell Time*)** : durée pendant laquelle un utilisateur lit un article, consulte une page ou regarde une vidéo après avoir cliqué ou balayé vers cet élément.
- **Taux de complétion (*Completion Rate*)** : pourcentage de lectures vidéo regardées jusqu'au bout (ou au-delà d'un seuil tel que 90 %).
- **Precision@K / Recall@K** : métriques hors ligne d'exactitude Top-K — Precision@K mesure la proportion d'éléments recommandés qui sont pertinents ; Recall@K mesure la proportion de tous les éléments pertinents capturés dans la liste Top-K. Voir [Métriques d'évaluation](./evaluation-and-serving/evaluation-metrics).
- **NDCG@K (*Normalized Discounted Cumulative Gain*)** : métrique de classement sensible à la position qui récompense le placement des éléments très pertinents en haut d'une liste Top-K.
- **MRR (*Mean Reciprocal Rank*)** : moyenne de `1 / rang` du *premier* élément pertinent sur l'ensemble des utilisateurs.
- L’**AUC** indique à quelle fréquence un article ayant reçu un clic devance un autre article affiché qui n’en a reçu aucun. Les égalités comptent pour moitié. Le **GAUC** fait la moyenne des AUC calculées par groupe, souvent par utilisateur.
- La **perte logarithmique (LogLoss ou entropie croisée binaire)** pénalise surtout les erreurs commises avec une forte confiance. Plus elle est faible, mieux c’est.
- **Couverture du catalogue et ILD** : métriques d'écosystème au-delà de la précision, mesurant quelle fraction du catalogue reçoit des impressions (**Couverture**) et à quel point les éléments sont variés au sein d'une même liste de recommandations (**ILD**, *Intra-List Diversity*).
- **Test A/B et Test A/A** : expériences en ligne randomisées comparant un algorithme de traitement à une référence de contrôle sur du trafic réel (**A/B**), ou comparant deux variantes identiques pour valider la répartition du trafic et la fiabilité de la journalisation (**A/A**).
