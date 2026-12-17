---
sidebar_position: 5
---

# Biais, pièges courants et guide de dépannage

Même des modèles mathématiquement solides sous-performent souvent en production à cause des **biais de rétroaction** et de bugs d'ingénierie subtils. Cette page récapitule les principaux biais des systèmes de recommandation et propose un guide pratique de dépannage.

## Biais courants en recommandation et méthodes de débiaisage

### 1. Biais de position (*Position Bias*)

Les utilisateurs cliquent bien plus souvent sur la position n° 1 que sur la position n° 10 simplement parce qu'ils regardent d'abord le haut de l'écran — pas nécessairement parce que la position n° 1 est plus pertinente.

- **Symptôme** : le modèle mémorise ce que le modèle précédent plaçait en tête, ce qui bloque toute amélioration.
- **Solutions** :
  - **Caractéristique de position + mise à zéro en inférence (PAL / modélisation sensible à la position)** : inclure `position` comme caractéristique (ou dans une petite tour auxiliaire) *pendant l'entraînement* afin que la tour principale apprenne la vraie pertinence ; au moment du *serving*, fixer `position = 0` (ou retirer la tour de position) pour tous les candidats.
  - **Pondération par propension inverse (IPS, *Inverse Propensity Scoring*)** : repondérer les exemples d'entraînement par `1 / P(examined | position)`, estimée à partir de petites expériences de permutation aléatoire.

### 2. Biais de popularité (effet « les riches s'enrichissent »)

Les éléments populaires reçoivent plus d'impressions → plus de clics → des scores prédits encore plus élevés → les éléments de niche et récents dépérissent.

- **Symptôme** : AUC hors ligne élevé, faible couverture du catalogue, découverte de la longue traîne stagnante.
- **Solutions** :
  - Appliquer la **correction logQ** lors de l'entraînement softmax *in-batch* Two-Tower (`logit_corrected = logit - log(p_item)`).
  - Pénaliser les éléments « hubs » dans ItemCF (`1 / sqrt(|N(i)| · |N(j)|)` ou similarité Swing).
  - Réserver un trafic d'exploration dédié ou favoriser la fraîcheur au reclassement.

### 3. Biais de sélection / d'exposition (*Selection / Exposure Bias*)

Vous n'observez des clics que sur les éléments que le **système actuel a décidé d'afficher**. Les éléments non affichés restent invisibles dans vos journaux d'entraînement.

- **Symptôme** : l'évaluation hors ligne favorise les modèles proches du modèle de production existant et sous-estime les canaux de récupération véritablement différents.
- **Solutions** :
  - Mélanger des négatifs aléatoires uniformes avec des négatifs issus des impressions lors de l'entraînement des modèles de récupération.
  - Collecter une petite **tranche d'exploration randomisée** (par ex. 0,5 % à 1 % du trafic) afin de constituer des jeux d'évaluation hors ligne non biaisés.

### 4. Boucles de rétroaction et chambres d'écho

Un utilisateur clique sur un sujet sensationnaliste ou très étroit → le modèle inonde le fil de ce sujet → l'utilisateur continue de cliquer faute d'alternatives → la rétention à long terme chute.

- **Solutions** :
  - Suivre la **rétention à long terme**, la **diversité intra-liste (ILD)** et les **signaux négatifs (masquage/signalement/rebond rapide)** comme garde-fous des tests A/B.
  - Utiliser le [reclassement pour la diversité MMR / DPP](./cold-start-and-reranking) ainsi que des plafonds de régulation par catégorie et par créateur.

## Pourquoi les métriques hors ligne progressent alors que les métriques en ligne chutent

L'un des moments les plus frustrants en ingénierie RecSys consiste à voir un gain de `+0,5 %` de GAUC hors ligne se transformer en `-1,0 %` de CTR en ligne. Vérifiez ces cinq causes dans l'ordre :

1. **Dérive des caractéristiques entraînement–serving** : une caractéristique présente une distribution, une gestion des valeurs nulles ou une fraîcheur légèrement différente en ligne par rapport au hors ligne. Comparez les histogrammes des caractéristiques journalisées en serving avec ceux de l'entraînement hors ligne.
2. **Désalignement de l'objectif hors ligne** : optimiser la seule prédiction de clic (`pCTR`) favorise souvent les titres racoleurs (*clickbait*) au détriment du temps de consultation, des achats ou de la rétention.
3. **Régression de latence** : un modèle plus lourd ajoute `+40 ms` de latence — incitant davantage d'utilisateurs à quitter avant l'affichage du fil ou déclenchant des timeouts/replis.
4. **Dérive de calibration** : l'ordre de classement (AUC) s'améliore, mais les probabilités prédites se décalent (`mean(pCTR) = 0,08` pour un CTR réel de `0,04`), ce qui dérègle la fusion multi-tâches en aval (`w1 · pCTR + w2 · pCVR`) ou les formules eCPM publicitaires.
5. **Fuite dans l'échantillonnage** : l'évaluation hors ligne a involontairement laissé fuiter des statistiques futures ou des négatifs non vus (voir [Ingénierie des caractéristiques et prévention des fuites de données](./feature-engineering-and-data)).

## Matrice de dépannage en production

| Symptôme | Causes racines les plus probables | Premières vérifications concrètes |
| --- | --- | --- |
| **Chute soudaine du CTR en ligne après déploiement** | Incompatibilité de schéma de caractéristiques, désalignement des tables d'ID/vocabulaires, sérialisation cassée ou déclenchement du repli sur timeout | Vérifier le taux de repli et la latence P99 ; inspecter le tableau de bord des taux de valeurs nulles ; comparer la distribution des scores à la version précédente |
| **Le modèle renvoie des scores quasi constants pour tous les éléments** | Bug de normalisation des caractéristiques (tous à NaN/zéro), ReLU morts / explosion de gradient ou incompatibilité de hachage d'ID | Journaliser les tenseurs d'entrée bruts sur 10 requêtes d'échantillon ; vérifier la variance des scores prédits et la norme des embeddings |
| **Les nouveaux éléments reçoivent zéro impression** | Canal de récupération contenu/fraîcheur absent, CTR d'élément non lissé (`0/0`) ou index ANN obsolète | Vérifier la présence de l'élément dans le canal fraîcheur ; confirmer l'a priori de lissage bayésien `α` ; vérifier le retard de rafraîchissement de l'index ANN |
| **Le fil affiche des éléments répétitifs ou en double** | Filtre des déjà vus expiré/cassé, déduplication absente entre canaux de récupération ou reclassement contourné | Inspecter le TTL Redis de `seen_items` ; vérifier la déduplication par ID avant classement ; contrôler les règles de dispersion/diversité du reclassement |
| **Pic de latence P99** | Expansion excessive du nombre de candidats, inférence non groupée par batch, contention sur clés chaudes Redis ou pauses GC | Décomposer les temps par étape via les traces ; plafonner le nombre de candidats par étape ; activer un cache LRU en mémoire locale pour les éléments chauds |
| **CTR élevé mais baisse de la rétention / du GMV** | Amplification du *clickbait*, optimisation mono-objectif ou pénalités insuffisantes sur les signaux négatifs | Auditer manuellement les éléments les plus affichés ; ajouter des tâches temps de consultation / complétion / achat et pénaliser les rebonds rapides (`< 3s`) |

## Discipline pratique de mise en production

Avant de déployer un nouveau modèle de récupération ou de classement à 100 % des utilisateurs :

1. **Trafic miroir (*Shadow Traffic / Dark Launch*)** : dupliquez les requêtes réelles vers le nouveau modèle sans impacter les utilisateurs ; vérifiez la latence P99, le taux d'erreur, le taux de caractéristiques nulles et la distribution des scores.
2. **Inspection manuelle (« Eyeball Test »)** : examinez les vrais Top-10 recommandés pour 10 à 20 comptes réels ou personas de test (nouvel utilisateur, utilisateur intensif, intérêt de niche). L'œil humain repère les bugs évidents (doublons, mauvaise langue, éléments périmés) plus vite que n'importe quelle métrique.
3. **Interleaving ou montée en charge progressive A/B** : déployez par paliers `1% -> 5% -> 20% -> 50% -> 100%`, en surveillant les garde-fous (latence, taux de masquage, couverture, calibration) à chaque étape.

## Références

- Chen, J., Dong, H., Wang, X., Feng, F., Wang, M., & He, X. (2023). [Bias and Debias in Recommender System: A Survey and Future Directions](https://arxiv.org/abs/2010.03240). *ACM TOIS*, 41(3).
- Guo, H., et al. (2019). [PAL: A Position-Bias Aware Learning Framework for CTR Prediction in Live Recommender Systems](https://doi.org/10.1145/3298689.3347033). *ACM RecSys 2019*.
- Joachims, T., Swaminathan, A., & Schnabel, T. (2017). [Unbiased Learning-to-Rank with Biased Feedback](https://arxiv.org/abs/1608.04468). *ACM WSDM 2017*.
- Zinkevich, M. (2017). [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml). Google.
