---
sidebar_position: 3
---

# Flux de vidéos courtes et de contenu

Les flux de vidéos courtes en plein écran (tels que TikTok, YouTube Shorts ou Instagram Reels) fonctionnent dans un **environnement immersif sans requête explicite (*zero-query*)**. Chaque balayage (*swipe*) fournit un retour implicite immédiat — durée de visionnage, revisionnages, mentions « j'aime », commentaires, partages ou passages instantanés — exigeant une adaptation ultra-rapide et un équilibrage attentif de l'écosystème de créateurs.

## En quoi la vidéo courte diffère des flux traditionnels

- **Immersion implicite sur un seul élément** : l'utilisateur ne choisit pas dans une grille de miniatures ; le système décide exactement quelle sera la vidéo suivante, ce qui rend le **temps de visionnage** et la **vitesse de *skip*** beaucoup plus informatifs que de simples clics binaires.
- **Publications nouvelles à haute fréquence** : des millions de nouvelles vidéos arrivent chaque jour sans aucun historique d'interaction, de sorte que l'allocation du trafic de démarrage à froid détermine directement la rétention des créateurs.
- **Arbitrages multi-objectifs** : maximiser uniquement le temps de visionnage brut favorise les vidéos trop longues ou pièges à clics ; les plateformes saines optimisent conjointement la complétion, les mentions « j'aime », les abonnements, les partages et la réduction des retours négatifs (« Pas intéressé » / balayage rapide).

## Architecture de bout en bout pour la vidéo courte

```text
                 ┌─────────────────────────────────────────┐
                 │  Flux d'événements temps réel (Kafka/Flink)│
                 │  (play_ms, finish, like, fast_skip)     │
                 └───────────────────┬─────────────────────┘
                                     ▼
Swipe ──► Récupération (500+) ──► Pré-classement (200) ──► Classement fin multi-tâches (50) ──► Reclassement (Top 6-10)
          ├── Two-Tower ANN                                ├── pFinish                          ├── Dispersion auteur/sujet
          ├── ItemCF / Swing                               ├── E[WatchTime]                     ├── Injection de contenu frais
          ├── Graphe d'abonnements                         ├── pLike / pShare / pFollow         └── Filtre de doublons vidéo
          └── Bassin de démarrage à froid                  └── pFastSkip (négatif)
```

## Solutions techniques clés

### 1. Éliminer le biais de durée dans le temps de visionnage

Prédire directement le nombre brut de secondes regardées pousse les modèles à favoriser systématiquement les vidéos de 3 minutes par rapport aux vidéos de 15 secondes, même lorsque la vidéo plus courte est bien plus engageante. Les méthodes de débiaisage courantes en production comprennent :

- **Quantiles par tranche de durée (D2Q)** : regrouper les vidéos par tranche de durée (par ex. 0–15 s, 15–30 s, 30–60 s, 60 s+) et prédire le **centile de temps de visionnage au sein de chaque tranche** plutôt que les secondes brutes.
- **Objectifs conjoints complétion + temps de lecture** : combiner `pFinish` (l'utilisateur a-t-il regardé ≥ 90 % de la vidéo ?) avec une durée de visionnage normalisée.

### 2. Classement fin multi-tâches et fusion des scores

Utilisez **MMoE** ou **PLE** pour prédire simultanément 5 à 8 signaux à partir de représentations partagées de la vidéo, de l'utilisateur et de la séquence temps réel :

```text
final_score =
    w_time   · normalized_watch_time
  + w_finish · pFinish
  + w_like   · pLike
  + w_share  · pShare
  + w_follow · pFollow
  - w_skip   · pFastSkip
  - w_neg    · pNotInterested
```

Les poids `(w_time, w_finish, ...)` sont réglés par **optimisation boîte noire (par ex. optimisation bayésienne / CMA-ES)** directement sur des tests A/B en ligne de rétention et de durée de session plutôt que par ajustements manuels approximatifs.

### 3. Bassins de trafic progressifs pour le démarrage à froid vidéo

Pour maintenir la motivation des créateurs et repérer rapidement les contenus viraux, les plateformes de vidéos courtes exploitent un **bassin de trafic par paliers** :

1. **Bassin d'amorçage initial (200–500 impressions)** : associer une vidéo nouvellement publiée, via des embeddings multimodaux (images vidéo, audio, transcription ASR, hashtags), à une petite audience de test pertinente.
2. **Évaluation par seuil de qualité** : mesurer le taux de complétion précoce, le taux de *fast-skip* et le taux d'engagement par rapport à des références de durée comparable.
3. **Promotion progressive** : les vidéos qui franchissent le seuil accèdent à des bassins plus larges (5 k → 50 k → 500 k+ impressions) et entrent automatiquement dans les index de récupération collaborative.

### 4. Adaptation de session en temps réel

Dans la vidéo courte, l'humeur d'un utilisateur change en 30 secondes. Maintenez une **séquence de session temps réel** glissante (les 20 à 50 dernières vidéos lues, ratios de visionnage et *skips*), mise à jour par pipelines de streaming en 1 à 3 secondes afin que le prochain rafraîchissement reflète immédiatement l'état d'esprit du moment — et s'écarte rapidement des sujets balayés sans intérêt.

## Reclassement et garde-fous d'écosystème

- **Contrôle de la fatigue par auteur et sujet** : ne jamais afficher consécutivement deux vidéos du même créateur ou utilisant exactement le même son de fond ; plafonner chaque catégorie au sein d'une fenêtre glissante de 10 vidéos.
- **Filtre de Bloom / déduplication d'historique** : empêcher strictement la répétition de vidéos déjà regardées d'une session à l'autre.
- **Filtre de qualité et de sûreté du contenu** : écarter les contenus non conformes aux règles, de basse résolution ou filigranés avant le classement fin.

## Références

- Zhao, Z., Hong, L., Wei, L., et al. (2019). [Recommending What Video to Watch Next: A Multitask Ranking System](https://doi.org/10.1145/3298689.3346997). *ACM RecSys 2019*.
- Zhan, R., Pei, C., Su, Q., et al. (2022). [Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation (D2Q)](https://doi.org/10.1145/3534678.3539092). *KDD 2022*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
