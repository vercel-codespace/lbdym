---
sidebar_position: 2
---

# Filtrage basé sur le contenu

Le **filtrage basé sur le contenu (*Content-Based Filtering*)** recommande des éléments dont les attributs correspondent aux préférences historiques d'un utilisateur. Contrairement au filtrage collaboratif, il s'appuie sur les **caractéristiques des éléments** (texte, tags, catégories, images, audio, métadonnées structurées) plutôt que sur les recoupements entre utilisateurs.

## Fonctionnement

Un pipeline basé sur le contenu comporte trois étapes :

1. **Représentation des éléments** : convertir chaque élément en un vecteur numérique de caractéristiques `x_i`.
2. **Construction du profil utilisateur** : agréger les vecteurs des éléments avec lesquels l'utilisateur a interagi positivement pour former un vecteur de profil utilisateur `p_u`.
3. **Appariement et scoring** : classer les éléments candidats non vus selon leur similarité avec `p_u` (par exemple, similarité cosinus ou classifieur appris).

### Extraction des caractéristiques d'éléments

- **Métadonnées structurées** : encodages *one-hot* ou *multi-hot* du genre, de la marque, de l'auteur, de la tranche de prix, de la langue ou de la localisation.
- **Contenu textuel** :
  - Approche classique : **TF-IDF** ou **BM25** sur les titres, descriptions et tags.
  - Approche moderne : embeddings denses pré-entraînés issus de modèles de langage (par ex. *sentence transformers*).
- **Contenu multimodal** : encodeurs visuels (par ex. CLIP/ViT) pour les photos produits ou miniatures vidéo, et encodeurs audio pour la musique ou les podcasts.

### Construction du profil utilisateur

Un profil utilisateur simple mais efficace consiste en une moyenne pondérée des vecteurs d'éléments consultés, intégrant une décroissance temporelle afin que les intérêts récents pèsent davantage :

```text
p_u = Σ_{i ∈ H(u)} w(u, i) · decay(t_now - t_i) · x_i
```

où `w(u, i)` reflète l'intensité de l'engagement (par ex. achat > mise en favori > clic) et `decay(Δt) = exp(-λ · Δt)` réduit le poids des interactions anciennes.

Alternativement, on peut entraîner un modèle supervisé par utilisateur (ou partagé) qui prédit si l'utilisateur `u` va interagir avec un élément à partir de `(user_features, item_features)`.

## Compromis face au filtrage collaboratif

| Dimension | Basé sur le contenu | Filtrage collaboratif |
| --- | --- | --- |
| **Démarrage à froid des nouveaux éléments** | Géré immédiatement grâce aux métadonnées | Difficile tant que les interactions ne s'accumulent pas |
| **Démarrage à froid des nouveaux utilisateurs** | Nécessite des préférences initiales ou des tags d'onboarding | Difficile tant que les interactions ne s'accumulent pas |
| **Connaissance du domaine** | Exige des métadonnées de qualité et de l'ingénierie de caractéristiques | Indépendant du domaine (utilise uniquement les ID d'interaction) |
| **Sérendipité** | Plus faible — tend à rester sur des sujets familiers | Plus élevée — découvre des motifs inter-sujets via les pairs |
| **Explicabilité** | Élevée (« Correspond aux tags : Python, Systèmes distribués ») | Moyenne (« Des utilisateurs aux goûts similaires ont aimé ceci ») |

## Systèmes de recommandation hybrides

En pratique, un filtrage purement basé sur le contenu crée une « bulle de filtres », tandis qu'un filtrage purement collaboratif peine sur les nouveaux éléments. Les systèmes en production adoptent presque toujours une approche **hybride** :

- **Récupération multi-canaux** : exécuter en parallèle une récupération basée sur le contenu et une récupération collaborative, puis fusionner les candidats avant le classement.
- **Fusion de caractéristiques** : fournir les embeddings de contenu aux côtés des embeddings d'ID collaboratifs dans un modèle de classement profond unifié (tel que Wide & Deep ou DeepFM).
- **Repli / basculement (*Fallback / Switching*)** : utiliser des recommandations basées sur le contenu pour les éléments froids ou les utilisateurs peu actifs, puis transférer progressivement le poids vers les signaux collaboratifs à mesure que le volume d'interactions augmente.

## Références

- Pazzani, M. J., & Billsus, D. (2007). [Content-Based Recommendation Systems](https://doi.org/10.1007/978-3-540-72079-9_10). In *The Adaptive Web*, Springer.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). [Content-based Recommender Systems: State of the Art and Trends](https://doi.org/10.1007/978-0-387-85820-3_3). In *Recommender Systems Handbook*, Springer.
