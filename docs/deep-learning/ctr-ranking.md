---
sidebar_position: 2
---

# CTR & Feature-Crossing Ranking

Once retrieval narrows millions of items down to a few hundred candidates, the **Fine Ranking** stage predicts precise engagement probabilities—such as Click-Through Rate (**CTR**), Conversion Rate (**CVR**), or expected watch time—using rich user, item, and contextual features.

## Why Feature Crossing Matters

In tabular recommendation data, most features are high-cardinality sparse categoricals (`user_id`, `item_id`, `category`, `city`, `hour_of_day`). Individual features are weak predictors; **combinations (crosses)** carry the real signal—for example, `device=mobile AND hour=22 AND category=short_video`.

## Evolution of Ranking Models

### 1. Logistic Regression (LR) & Manual Crosses

Linear models over sparse one-hot features are fast and interpretable, but require tedious manual feature engineering to create pairwise crosses and fail to generalize to unseen feature combinations.

### 2. Factorization Machines (FM)

FM automatically models all 2nd-order feature interactions by assigning each feature `i` a dense embedding vector `v_i ∈ R^k`:

```text
y_hat = w_0 + Σ_i w_i · x_i + Σ_i Σ_{j > i} dot(v_i, v_j) · x_i · x_j
```

Even if two features never co-occurred in training, their interaction can still be estimated through their learned embeddings. Furthermore, the pairwise sum reformulates to **O(k · n)** time instead of `O(k · n^2)`.

### 3. Wide & Deep

Introduced by Google Play, **Wide & Deep** jointly trains two components:

- **Wide (Memorization)**: A linear model over raw features and handcrafted crosses that memorizes specific co-occurrence rules.
- **Deep (Generalization)**: An embedding layer + MLP that generalizes to unseen feature combinations.

```text
p(click | x) = σ( W_wide^T [x, cross(x)] + W_deep^T a^(L) + b )
```

### 4. DeepFM

**DeepFM** replaces the manually engineered Wide component with an **FM layer** that **shares the exact same feature embeddings** with the Deep MLP. This removes manual cross engineering while capturing both low-order (2nd-order) and high-order nonlinear interactions end to end.

### 5. Deep & Cross Network (DCN / DCN-v2)

Standard MLPs are surprisingly inefficient at learning multiplicative feature crosses (`x_1 · x_2 · x_3`). **DCN** introduces explicit **Cross Layers** alongside a Deep MLP:

```text
x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
```

Each layer increases the polynomial degree of feature interactions by 1, providing bounded-degree explicit crosses with low parameter overhead.

## Model Comparison

| Model | Memorization / Low-Order | High-Order Interactions | Manual Crosses Needed? |
| --- | --- | --- | --- |
| **LR** | Linear + manual crosses | No | Yes |
| **FM** | Automatic 2nd-order | No | No |
| **Wide & Deep** | Wide linear + crosses | Implicit (MLP) | Yes (Wide side) |
| **DeepFM** | Automatic 2nd-order (FM) | Implicit (MLP) | No |
| **DCN-v2** | Explicit bounded-degree crosses | Implicit (MLP) + Explicit | No |

## Multi-Task Learning (MMoE & PLE)

Real platforms rarely optimize CTR alone (clickbait gets clicks without satisfaction). Modern ranking systems predict multiple targets simultaneously—e.g., `pCTR`, `pCVR`, `pLike`, `E[WatchTime]`—using architectures like **MMoE (Multi-gate Mixture-of-Experts)** or **PLE (Progressive Layered Extraction)** to share representations while preventing negative transfer between conflicting tasks. Final ranking combines predictions into a business score, such as:

```text
final_score = pCTR^α · (1 + β · E[WatchTime]) · (1 + γ · pLike)
```

## References

- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *IEEE ICDM 2010*.
- Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792). *DLRS @ RecSys 2016*.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247). *IJCAI 2017*.
- Wang, R., Fu, B., Fu, G., & Wang, M. (2017). [Deep & Cross Network for Ad Click Predictions (DCN)](https://arxiv.org/abs/1708.05123). *ADKDD 2017*.
- Wang, R., Shivanna, R., Cheng, D. Z., et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). *WWW 2021*.
- Ma, J., Zhao, Z., Yi, X., et al. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE)](https://doi.org/10.1145/3219819.3220007). *KDD 2018*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
