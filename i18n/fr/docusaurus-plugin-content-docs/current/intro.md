---
sidebar_position: 1
slug: /intro
---

# Vue d'ensemble des algorithmes de recommandation

Les systèmes de recommandation prédisent quels éléments (produits, articles, vidéos, morceaux de musique ou contacts) sont les plus pertinents pour un utilisateur donné dans un contexte précis. Plutôt que de reposer sur un unique modèle monolithique, les systèmes de recommandation modernes en production adoptent une **architecture en entonnoir multi-étapes** afin d'équilibrer pertinence, latence et diversité sur des millions de candidats.

## Le pipeline multi-étapes

Lorsqu'il faut répondre à une requête utilisateur avec un budget de latence strict (généralement 50 à 200 ms de bout en bout), il est impossible de scorer chaque élément d'un catalogue de plusieurs millions d'articles avec un réseau de neurones lourd. Les systèmes réduisent donc progressivement l'ensemble des candidats :

```text
Catalogue complet d'éléments (10^6 - 10^8 éléments)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. Récupération / Rappel (10^2 - 10^3)  │  Génération rapide de candidats (CF, Two-Tower + ANN, règles)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. Pré-classement (optionnel, ~10^2)    │  Modèle léger pour filtrer rapidement les candidats
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. Classement fin (~10 - 50)            │  Modèles riches à croisement / séquentiels (DeepFM, DCN, DIN)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. Reclassement (Top-K affiché)         │  Diversité (MMR/DPP), règles métier, déduplication, régulation
└─────────────────────────────────────────┘
```

### Responsabilités de chaque étape

| Étape | Objectif | Taille typique des candidats | Algorithmes courants |
| --- | --- | --- | --- |
| **Récupération (Retrieval / Recall)** | Maximiser la couverture des éléments pertinents avec une latence très faible | Millions → Centaines | ItemCF, Swing, factorisation matricielle, Two-Tower + ANN |
| **Pré-classement (Coarse Ranking)** | Filtrer à faible coût les résultats issus de la récupération multi-canaux | Milliers → Centaines | Régression logistique, MLP léger, modèles distillés |
| **Classement fin (Fine Ranking)** | Prédire précisément les objectifs d'engagement (CTR, CVR, temps de visionnage) | Centaines → Dizaines | FM, Wide & Deep, DeepFM, DCN, DIN, multi-tâches (MMoE) |
| **Reclassement (Re-ranking)** | Optimiser l'expérience à l'échelle de la liste plutôt que les scores individuels | Dizaines → Top-K final | MMR, DPP, Transformers *listwise*, contraintes métier |

## Retour explicite vs implicite

Les modèles de recommandation apprennent à partir de deux grandes catégories de signaux utilisateur :

- **Retour explicite (*explicit feedback*)** : expressions directes de préférence telles que les notes de 1 à 5 étoiles, les mentions « j'aime » / « je n'aime pas » ou les avis. Le signal est très clair, mais extrêmement parcimonieux car la plupart des utilisateurs notent rarement les éléments.
- **Retour implicite (*implicit feedback*)** : journaux comportementaux tels que les clics, vues, temps de consultation, ajouts au panier, achats ou passages rapides (*skips*). Ces signaux sont abondants et reflètent le comportement réel, mais ils sont bruités (l'absence de clic ne signifie pas toujours un désintérêt ; un clic peut être accidentel).

Les systèmes modernes à grande échelle s'appuient principalement sur le **retour implicite**, en combinant souvent plusieurs objectifs (clic, complétion, mention « j'aime », achat) grâce à l'apprentissage multi-tâches.

## Feuille de route de la documentation

- **Intuition de bout en bout** : [Comment fonctionne une requête de recommandation](./request-walkthrough) — suivez une vraie requête utilisateur à travers toutes les étapes avec des chiffres concrets.
- **Fondamentaux** : [Filtrage collaboratif](./fundamentals/collaborative-filtering), [Filtrage basé sur le contenu](./fundamentals/content-based) et [Factorisation matricielle](./fundamentals/matrix-factorization).
- **Modèles de Deep Learning** : [Récupération Two-Tower](./deep-learning/two-tower-retrieval), [Classement CTR et croisement de caractéristiques](./deep-learning/ctr-ranking) et [Recommandation séquentielle](./deep-learning/sequential-recommendation).
- **Évaluation et production** : [Métriques d'évaluation](./evaluation-and-serving/evaluation-metrics), [Démarrage à froid et reclassement](./evaluation-and-serving/cold-start-and-reranking), [Ingénierie des caractéristiques et échantillonnage](./evaluation-and-serving/feature-engineering-and-data), [Serving en ligne et recherche ANN](./evaluation-and-serving/serving-architecture-and-ann) et [Biais et guide de dépannage](./evaluation-and-serving/debugging-and-biases).
- **Tutoriels pratiques** : [Implémentation de bout en bout](./practical-tutorials/end-to-end-implementation), [E-commerce](./practical-tutorials/ecommerce-recommendation), [Flux de vidéos courtes](./practical-tutorials/short-video-feed), [Flux d'actualités et sociaux](./practical-tutorials/news-and-social-feed) et [Atelier pratique : mini système de recommandation multi-étapes](./practical-tutorials/hands-on-mini-recsys).
- **Glossaire** : [Glossaire des termes](./glossary).
- **Références** : [Lectures complémentaires et index d'articles](./references).

## Références

- Ricci, F., Rokach, L., & Shapira, B. (Eds.). *Recommender Systems Handbook*. Springer.
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
