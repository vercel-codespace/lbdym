---
sidebar_position: 3
---

# Factorisation matricielle

Comment attribuer un score à la montre GPS pour Alice alors que la case est vide dans le [tableau des clics](./collaborative-filtering) ? La **factorisation matricielle (MF)** apprend à construire deux tableaux plus petits à partir des clics. Le premier associe à chaque personne une courte liste de nombres, ou **vecteur**. Le second associe à chaque produit un vecteur de même longueur. On appelle ces vecteurs appris des **embeddings**.

## De deux vecteurs à un score

Supposons que le vecteur d’Alice soit `[2, 1]`. Pour le comparer à celui d’un produit, multipliez les nombres qui occupent la même position, puis additionnez les résultats. C’est le **produit scalaire**.

| Produit | Vecteur d’exemple | Score pour Alice |
| --- | --- | --- |
| Gel énergétique | `[3, 0]` | `2 × 3 + 1 × 0 = 6` |
| Montre GPS | `[0, 3]` | `2 × 0 + 1 × 3 = 3` |

Pour Alice, le gel arrive en tête. Pour une personne dont le vecteur est `[1, 2]`, les scores s’inversent et la montre passe devant. Ces nombres fictifs illustrent le classement. Un score de 6 n’a pas de sens précis à lui seul.

## D’où viennent ces nombres ?

Pendant l’**entraînement**, le modèle ajuste les vecteurs à plusieurs reprises pour mieux refléter les comportements passés. Une méthode consiste à favoriser le classement d’un produit qui a reçu un clic devant un autre qui n’en a pas reçu. Si Carol clique sur la montre, l’entraînement peut modifier le vecteur de la montre. Le score pour Alice peut changer lui aussi, car la montre a le même vecteur pour tout le monde.

Chaque position du vecteur est un **facteur latent**. Elle traduit un motif appris à partir des données, parfois difficile à nommer aussi simplement que « course à pied ». Dans les formules qui suivent, `k` est le nombre de facteurs par vecteur. Ici, `k = 2`.

## Formules et méthodes d’entraînement (facultatif)

Étant donné une matrice d'interactions creuse `R` de dimensions `|U| × |I|`, la factorisation matricielle approche chaque entrée par le produit scalaire d'un vecteur latent utilisateur `p_u` et d'un vecteur latent élément `q_i`, souvent enrichi de termes de biais global et par entité :

```text
r_hat(u, i) = μ + b_u + b_i + dot(p_u, q_i)
```

- `μ` : note moyenne globale ou niveau de référence des interactions.
- `b_u` : biais utilisateur (capture les utilisateurs qui notent systématiquement plus haut ou cliquent davantage).
- `b_i` : biais élément (capture les éléments universellement populaires ou de haute qualité).
- `p_u, q_i ∈ R^k` : vecteurs latents appris représentant les préférences utilisateur et les attributs de l'élément.

## Objectifs d'entraînement

### 1. Retour explicite (FunkSVD / MF avec biais)

Pour des notes explicites, on minimise l'erreur quadratique régularisée sur les entrées observées `(u, i) ∈ Ω` :

```text
L = Σ_{(u, i) ∈ Ω} [(r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)]
```

Optimisé via la **descente de gradient stochastique (SGD)** ou les **moindres carrés alternés (ALS)**.

### 2. Retour implicite (ALS pondéré)

Pour les signaux implicites (clics, lectures, vues), Hu, Koren et Volinsky ont formulé un objectif pondéré par la confiance sur l'ensemble des paires utilisateur–élément :

- Préférence binaire : `pref(u, i) = 1` si l'utilisateur `u` a interagi avec l'élément `i`, sinon `0`.
- Poids de confiance : `c(u, i) = 1 + α · count(u, i)` (des interactions répétées plus fortes reçoivent une confiance plus élevée).

```text
L = Σ_{u, i} c(u, i) · (pref(u, i) - dot(p_u, q_i))^2 + λ · (Σ_u ‖p_u‖^2 + Σ_i ‖q_i‖^2)
```

Comme la fixation de `Q` transforme la résolution de chaque `p_u` en un problème de régression ridge à solution analytique fermée (et inversement), **ALS** se parallélise très proprement sur des jeux de données massifs.

### 3. Classement par paires (BPR-MF)

Les fonctions de perte ponctuelles (*pointwise*) optimisent la précision des notes plutôt que l'ordre du Top-K. Le **Bayesian Personalized Ranking (BPR)** optimise directement l'ordre relatif en échantillonnant des triplets `(u, i+, i-)`, où `i+` est un élément observé et `i-` un élément négatif non observé :

```text
L_BPR = - Σ_{(u, i+, i-)} log( σ( score(u, i+) - score(u, i-) ) ) + λ · ‖Θ‖^2
```

où `σ(x) = 1 / (1 + exp(-x))` est la fonction sigmoïde.

## Étape minimale de mise à jour SGD (Python)

```python
import numpy as np


def sgd_step(
    u: int,
    i: int,
    rating: float,
    mu: float,
    bu: np.ndarray,
    bi: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr: float = 0.01,
    reg: float = 0.02,
) -> float:
    pred = mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i]))
    err = rating - pred

    bu[u] += lr * (err - reg * bu[u])
    bi[i] += lr * (err - reg * bi[i])

    p_old = P[u].copy()
    P[u] += lr * (err * Q[i] - reg * P[u])
    Q[i] += lr * (err * p_old - reg * Q[i])
    return err * err
```

## Considérations pratiques

- **Avantages** : gère bien mieux la parcimonie que le CF par voisinage ; produit des embeddings compacts prêts pour une récupération rapide par plus proches voisins.
- **Inconvénients** : la factorisation matricielle pure ne peut pas intégrer naturellement des caractéristiques auxiliaires riches (contexte, heure de la journée, démographie utilisateur, texte des éléments). Les **Factorization Machines (FM)** et les **modèles neuronaux Two-Tower** étendent MF pour prendre en charge des caractéristiques auxiliaires arbitraires.

## Références

- Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). *IEEE Computer*, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). *IEEE ICDM 2008*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI 2009*.
