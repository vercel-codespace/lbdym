---
sidebar_position: 3
---

# Matrix Factorization

**Matrix Factorization (MF)** maps both users and items into a shared low-dimensional **latent factor space** of dimension `k` (typically 32–256). Instead of memorizing sparse pairwise overlaps, MF learns dense embeddings that generalize across unseen user–item pairs.

## Core Formulation

Given a sparse interaction matrix `R` of shape `|U| × |I|`, matrix factorization approximates each entry as the inner product of a user latent vector `p_u` and an item latent vector `q_i`, often augmented with global and entity bias terms:

```text
r_hat(u, i) = μ + b_u + b_i + dot(p_u, q_i)
```

- `μ`: Global average rating or interaction baseline.
- `b_u`: User bias (captures users who consistently rate higher or click more).
- `b_i`: Item bias (captures universally popular or high-quality items).
- `p_u, q_i ∈ R^k`: Learned latent preference and item attribute vectors.

## Training Objectives

### 1. Explicit Feedback (FunkSVD / Biased MF)

For explicit ratings, minimize regularized squared error over observed entries `(u, i) ∈ Ω`:

```text
L = Σ_{(u, i) ∈ Ω} (r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)
```

Optimized via **Stochastic Gradient Descent (SGD)** or **Alternating Least Squares (ALS)**.

### 2. Implicit Feedback (Weighted ALS)

For implicit signals (clicks, plays, views), Hu, Koren & Volinsky formulated a confidence-weighted objective over all user–item pairs:

- Binary preference: `pref(u, i) = 1` if user `u` interacted with item `i`, else `0`.
- Confidence weight: `c(u, i) = 1 + α · count(u, i)` (stronger repeated interactions receive higher confidence).

```text
L = Σ_{u, i} c(u, i) · (pref(u, i) - dot(p_u, q_i))^2 + λ · (Σ_u ‖p_u‖^2 + Σ_i ‖q_i‖^2)
```

Because fixing `Q` makes solving for every `p_u` a closed-form ridge regression problem (and vice versa), **ALS** parallelizes cleanly across massive datasets.

### 3. Pairwise Ranking (BPR-MF)

Pointwise losses optimize rating accuracy rather than top-K ordering. **Bayesian Personalized Ranking (BPR)** directly optimizes relative order by sampling triplets `(u, i+, i-)`, where `i+` is an observed item and `i-` is an unobserved negative item:

```text
L_BPR = - Σ_{(u, i+, i-)} log( σ( score(u, i+) - score(u, i-) ) ) + λ · ‖Θ‖^2
```

where `σ(x) = 1 / (1 + exp(-x))` is the sigmoid function.

## Minimal SGD Update Step (Python)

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

## Practical Considerations

- **Pros**: Handles sparsity far better than neighborhood CF; produces compact embeddings ready for fast nearest-neighbor retrieval.
- **Cons**: Pure MF cannot naturally incorporate rich side features (context, time of day, user demographics, item text). **Factorization Machines (FM)** and **Two-Tower neural models** extend MF to support arbitrary side features.

## References

- Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). *IEEE Computer*, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). *IEEE ICDM 2008*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI 2009*.
