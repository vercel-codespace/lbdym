---
sidebar_position: 3
---

# Recommandation séquentielle

Les centres d'intérêt des utilisateurs sont **dynamiques et multiples** : une personne qui consulte des casques audio le matin peut chercher des chaussures de course le soir. Les **modèles de recommandation séquentielle** traitent l'historique d'interactions récent d'un utilisateur comme une séquence ordonnée `[i_1, i_2, ..., i_T]` plutôt que comme un sac d'éléments non ordonné.

## Attention ciblée : DIN (Deep Interest Network)

Une couche de pooling classique moyenne tous les embeddings d'éléments historiques en un unique vecteur utilisateur de taille fixe. Cela brouille des intérêts variés : si un utilisateur a récemment consulté des ordinateurs portables, des guitares et du café en grains, la moyenne des trois dilue le signal lorsqu'on évalue un moulin à café candidat.

**DIN** résout ce problème en appliquant une **activation locale (attention ciblée)** conditionnée par l'élément candidat `v_target` :

```text
u(v_target) = Σ_{j=1..T} a(e_j, v_target) · e_j
```

- Les éléments de l'historique pertinents vis-à-vis de `v_target` reçoivent des poids d'attention élevés `a(e_j, v_target)`.
- Les éléments historiques non pertinents reçoivent un poids proche de zéro.
- Notamment, DIN **ne force pas** les poids d'attention à sommer à 1 (pas de normalisation softmax), ce qui préserve l'intensité de l'intérêt (un utilisateur ayant cliqué sur 10 produits autour du café obtient une activation plus forte que celui n'en ayant cliqué qu'un seul).

**DIEN (*Deep Interest Evolution Network*)** étend DIN en ajoutant une couche séquentielle GRU munie d'une porte de mise à jour attentionnelle (AUGRU) afin de modéliser l'évolution des intérêts étape par étape dans le temps.

## Auto-attention : SASRec et BERT4Rec

Inspirées des Transformers en NLP, les architectures d'auto-attention capturent les dépendances à longue portée dans la séquence d'interactions d'un utilisateur :

- **SASRec (*Self-Attentive Sequential Recommendation*)** : utilise des blocs Transformer causaux (de gauche à droite) pour prédire l'élément suivant `i_{t+1}` à partir de `[i_1, ..., i_t]`. Rapide à entraîner et efficace aussi bien pour la récupération que pour l'extraction de caractéristiques séquentielles.
- **BERT4Rec** : utilise une auto-attention bidirectionnelle avec prédiction d'éléments masqués (objectif *cloze*), permettant d'exploiter le contexte avant et après une position masquée lors de l'entraînement.

## Modélisation de longues séquences (SIM / TWIN)

Dans les flux à haute fréquence (vidéos courtes, e-commerce), les utilisateurs accumulent des milliers d'interactions historiques, bien au-delà de ce qu'une attention complète peut traiter dans les limites de latence en ligne. Les **Search-based Interest Models (SIM)** adoptent une approche en deux étapes :

1. **General Search Unit (GSU)** : filtre rapidement le long historique d'un utilisateur (par ex. les 10 000 derniers événements) pour n'en conserver que les ~50 à 100 éléments les plus liés au candidat (par correspondance de catégorie ou similarité d'embeddings).
2. **Exact Search Unit (ESU)** : exécute une attention ciblée complète (de type DIN) uniquement sur ces éléments historiques filtrés.

## Conseils pratiques pour les modèles séquentiels

- **Encodages de position et d'écart temporel** : incluez à la fois la position relative et le temps écoulé (`log(t_now - t_j)`) afin que le modèle distingue une action d'il y a 2 minutes d'une action d'il y a 2 semaines.
- **Embeddings de type de comportement** : distinguez les clics, achats, *skips* et retours négatifs au sein d'une même séquence.
- **Prévention de la fuite de caractéristiques** : construisez toujours les séquences d'entraînement strictement à partir d'interactions survenues **avant** l'horodatage de l'événement cible.

## Références

- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
- Zhou, G., Mou, N., Fan, Y., et al. (2019). [Deep Interest Evolution Network for Click-Through Rate Prediction (DIEN)](https://arxiv.org/abs/1809.03672). *AAAI 2019*.
- Kang, W.-C., & McAuley, J. (2018). [Self-Attentive Sequential Recommendation (SASRec)](https://arxiv.org/abs/1808.09781). *IEEE ICDM 2018*.
- Sun, F., Liu, J., Wu, J., et al. (2019). [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690). *CIKM 2019*.
- Pi, Q., Zhou, G., Zhang, Y., et al. (2020). [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction (SIM)](https://arxiv.org/abs/2006.05639). *CIKM 2020*.
