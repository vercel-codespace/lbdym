---
sidebar_position: 2
---

# Filtrage basé sur le contenu

La boutique vient d’ajouter une paire de chaussures de course. Personne n’a encore cliqué dessus. Peut-on déjà la proposer à Alice ? Oui. Le **filtrage basé sur le contenu** compare ce que la boutique sait de chaque produit avec les intérêts qu’Alice a manifestés. Un détail comme la catégorie du produit s’appelle une **caractéristique**.

## De la catégorie au score

1. **Décrivez chaque produit.** Un **vecteur** est une liste ordonnée de nombres. Réservez trois positions pour `[chaussures, chaussettes, nutrition]`. Un `1` indique la catégorie du produit. On obtient `[1, 0, 0]` pour les chaussures Pro et `[0, 1, 0]` pour les chaussettes de trail.
2. **Créez le profil d’Alice.** Alice a cliqué sur les deux produits. Faites la moyenne des deux valeurs à chaque position pour obtenir `[0.5, 0.5, 0]`.
3. **Attribuez un score aux produits.** Lisez la valeur de chaque catégorie dans le profil. Les nouvelles chaussures obtiennent `0.5` et le gel énergétique `0`. Ces scores servent à comparer les produits. Le zéro signifie simplement qu’Alice n’a encore cliqué sur aucun produit de cette catégorie.

Le [filtrage collaboratif](./collaborative-filtering) a repéré un lien entre les chaussures et le gel qui échappe à ce classement par catégorie. En combinant les deux méthodes, Alice peut découvrir le gel et les nouvelles chaussures.

Ici, nous avons choisi la signification de chaque position du vecteur. Un modèle peut-il apprendre ces relations tout seul ? Découvrez la [factorisation matricielle](./matrix-factorization).

## Autres façons de décrire les produits (facultatif)

- **Métadonnées structurées** : encodages *one-hot* ou *multi-hot* du genre, de la marque, de l'auteur, de la tranche de prix, de la langue ou de la localisation.
- **Contenu textuel** :
  - Approche classique : **TF-IDF** ou **BM25** sur les titres, descriptions et tags.
  - Approche moderne : embeddings denses pré-entraînés issus de modèles de langage (par ex. *sentence transformers*).
- **Contenu multimodal** : encodeurs visuels (par ex. CLIP/ViT) pour les photos produits ou miniatures vidéo, et encodeurs audio pour la musique ou les podcasts.

### Construction du profil utilisateur

Pour privilégier les clics récents, attribuez un poids positif `a_i` à chaque produit `i` de l’historique `H(u)`. Multipliez chaque vecteur `x_i` par son poids, puis divisez la somme des résultats par le poids total pour obtenir le profil `p_u`.

```text
a_i = w(u, i) · decay(t_now - t_i)
p_u = (Σ_{i ∈ H(u)} a_i · x_i) / (Σ_{i ∈ H(u)} a_i)
```

Ici, `w(u, i)` reflète l'intensité de l'engagement (par ex. achat > mise en favori > clic) et `decay(Δt) = exp(-λ · Δt)` réduit le poids des interactions anciennes.

Si l’historique est vide, vous pouvez partir des catégories choisies par l’utilisateur ou proposer des produits populaires.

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

Un système **hybride** peut combiner ces deux sources d’information à différentes étapes de la recommandation.

- **Récupération multi-canaux** : exécuter en parallèle une récupération basée sur le contenu et une récupération collaborative, puis fusionner les candidats avant le classement.
- **Fusion de caractéristiques** : fournir les embeddings de contenu aux côtés des embeddings d'ID collaboratifs dans un modèle de classement profond unifié (tel que Wide & Deep ou DeepFM).
- **Repli / basculement (*Fallback / Switching*)** : utiliser des recommandations basées sur le contenu pour les éléments froids ou les utilisateurs peu actifs, puis transférer progressivement le poids vers les signaux collaboratifs à mesure que le volume d'interactions augmente.

## Références

- Pazzani, M. J., & Billsus, D. (2007). [Content-Based Recommendation Systems](https://doi.org/10.1007/978-3-540-72079-9_10). In *The Adaptive Web*, Springer.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). [Content-based Recommender Systems: State of the Art and Trends](https://doi.org/10.1007/978-0-387-85820-3_3). In *Recommender Systems Handbook*, Springer.
