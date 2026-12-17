---
sidebar_position: 1
---

# Récupération Two-Tower

L'architecture **Two-Tower (*Dual Encoder*)** constitue le modèle d'apprentissage profond standard pour l'étape de **récupération (génération de candidats)** à grande échelle. Elle généralise la factorisation matricielle en encodant des caractéristiques riches sur l'utilisateur, le contexte et l'élément à l'aide de deux réseaux de neurones distincts.

## Architecture

```text
Caractéristiques utilisateur et contexte     Caractéristiques élément
(ID utilisateur, historique, appareil, heure)(ID élément, catégorie, texte, créateur)
            │                                       │
            ▼                                       ▼
   ┌─────────────────┐                     ┌─────────────────┐
   │ Tour Utilisateur│                     │  Tour Élément   │
   │(Embeddings + MLP)│                     │(Embeddings + MLP)│
   └─────────────────┘                     └─────────────────┘
            │                                       │
            ▼                                       ▼
 Vecteur utilisateur u ∈ R^d             Vecteur élément v ∈ R^d
            └───────────────► dot(u, v) ◄───────────┘
                           (ou cosinus / τ)
```

Parce que les deux tours n'interagissent **qu'au niveau** du produit scalaire final (ou de la similarité cosinus), le système peut découpler l'indexation hors ligne du serving en ligne :

1. **Hors ligne** : calculer les embeddings d'éléments `v_i` pour l'ensemble du catalogue et les indexer dans une base vectorielle **ANN (*Approximate Nearest Neighbor*)** (par ex. FAISS, ScaNN, HNSW ou Milvus).
2. **En ligne** : pour chaque requête, exécuter **uniquement la Tour Utilisateur** une seule fois pour produire `u`, puis interroger l'index ANN afin d'obtenir les Top-K vecteurs d'éléments les plus proches en quelques millisecondes.

## Entraînement avec Sampled Softmax et négatifs dans le batch

Calculer un softmax sur des millions d'éléments à chaque itération est prohibitif sur le plan calculatoire. Les modèles Two-Tower utilisent donc généralement l'**échantillonnage de négatifs dans le batch (*in-batch negative sampling*)** :

- Pour un mini-batch de `B` paires positives `(u_1, v_1), ..., (u_B, v_B)`, chaque élément `v_j` (`j ≠ i`) du même batch joue le rôle d'exemple négatif pour l'utilisateur `u_i`.
- On calcule la matrice de similarité `B × B` définie par `S[i, j] = cos(u_i, v_j) / τ`, où `τ` est un hyperparamètre de température (par ex. `0.05`–`0.2`).
- On applique une perte d'entropie croisée de sorte que les entrées diagonales `(i, i)` maximisent leur probabilité.

### Correction LogQ du biais d'échantillonnage

Les négatifs dans le batch sont naturellement échantillonnés proportionnellement à la popularité des éléments (les éléments populaires apparaissent dans davantage de batches). Sans correction, les éléments populaires sont excessivement pénalisés en tant que négatifs. La **correction LogQ** ajuste les logits pendant l'entraînement :

```text
logit_corrected(u, i) = sim(u, i) / τ - log(P(i))
```

où `P(i)` est la probabilité d'échantillonnage estimée de l'élément `i` dans le flux d'entraînement. Au moment du serving, le terme correctif `- log(P(i))` est retiré (ou ajusté si l'on souhaite atténuer la popularité).

## Principaux compromis d'ingénierie

- **Absence de croisements précoces (*Early Cross-Features*)** : puisque les caractéristiques utilisateur et élément ne peuvent pas interagir avant le produit scalaire final, les modèles Two-Tower ne capturent pas d'interactions fines telles que « l'utilisateur a cliqué sur cette marque précise il y a 5 minutes ». Ce rôle revient à l'étape de **classement fin**.
- **Négatifs difficiles (*Hard Negatives*)** : des négatifs purement aléatoires ou issus du batch sont souvent trop faciles à distinguer. L'ajout de **négatifs difficiles** (par ex. des éléments affichés mais non cliqués, ou modérément similaires) affine la frontière de décision — même si un excès de faux négatifs peut dégrader le rappel.
- **Choix de l'index ANN** :
  - **IVF-PQ** : économe en mémoire pour des centaines de millions de vecteurs.
  - **HNSW** : rappel très élevé et faible latence lorsque le budget mémoire le permet.

## Références

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., Yang, J., Hong, L., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW)](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
