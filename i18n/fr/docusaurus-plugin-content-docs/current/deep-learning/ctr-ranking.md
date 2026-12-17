---
sidebar_position: 2
---

# Classement CTR et croisement de caractéristiques

Une fois que la récupération a ramené des millions d'éléments à quelques centaines de candidats, l'étape de **classement fin (*Fine Ranking*)** prédit avec précision des probabilités d'engagement — telles que le taux de clic (**CTR**), le taux de conversion (**CVR**) ou le temps de visionnage attendu — à l'aide de caractéristiques riches sur l'utilisateur, l'élément et le contexte.

## Pourquoi le croisement de caractéristiques est essentiel

Dans les données tabulaires de recommandation, la majorité des caractéristiques sont catégorielles creuses à forte cardinalité (`user_id`, `item_id`, `category`, `city`, `hour_of_day`). Prises isolément, ces variables sont des prédicteurs faibles ; ce sont leurs **combinaisons (croisements)** qui portent le véritable signal — par exemple, `device=mobile ET hour=22 ET category=short_video`.

## Évolution des modèles de classement

### 1. Régression logistique (LR) et croisements manuels

Les modèles linéaires sur des caractéristiques *one-hot* creuses sont rapides et interprétables, mais exigent une ingénierie manuelle fastidieuse pour créer des croisements par paires et ne généralisent pas aux combinaisons jamais rencontrées.

### 2. Factorization Machines (FM)

FM modélise automatiquement toutes les interactions de caractéristiques d'ordre 2 en attribuant à chaque caractéristique `i` un vecteur d'embedding dense `v_i ∈ R^k` :

```text
y_hat = w_0 + Σ_i w_i · x_i + Σ_i Σ_{j > i} dot(v_i, v_j) · x_i · x_j
```

Même si deux caractéristiques n'ont jamais co-occurré lors de l'entraînement, leur interaction peut être estimée via leurs embeddings appris. De plus, la somme par paires se reformule en temps **O(k · n)** au lieu de `O(k · n^2)`.

### 3. Wide & Deep

Introduit pour Google Play, **Wide & Deep** entraîne conjointement deux composants :

- **Wide (Mémorisation)** : un modèle linéaire sur les caractéristiques brutes et des croisements conçus à la main, qui mémorise des règles de co-occurrence spécifiques.
- **Deep (Généralisation)** : une couche d'embeddings suivie d'un MLP qui généralise à des combinaisons de caractéristiques inédites.

```text
p(click | x) = σ( W_wide^T [x, cross(x)] + W_deep^T a^(L) + b )
```

### 4. DeepFM

**DeepFM** remplace le composant Wide conçu manuellement par une **couche FM** qui **partage exactement les mêmes embeddings de caractéristiques** que le MLP Deep. Cela supprime l'ingénierie manuelle de croisements tout en capturant de bout en bout les interactions d'ordre faible (ordre 2) et les interactions non linéaires d'ordre élevé.

### 5. Deep & Cross Network (DCN / DCN-v2)

Les MLP standards se révèlent étonnamment inefficaces pour apprendre des croisements multiplicatifs (`x_1 · x_2 · x_3`). **DCN** introduit des **couches Cross** explicites en parallèle d'un MLP Deep :

```text
x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
```

Chaque couche augmente de 1 le degré polynomial des interactions de caractéristiques, fournissant des croisements explicites de degré borné avec un faible surcoût en paramètres.

## Comparaison des modèles

| Modèle | Mémorisation / Ordre faible | Interactions d'ordre élevé | Croisements manuels requis ? |
| --- | --- | --- | --- |
| **LR** | Linéaire + croisements manuels | Non | Oui |
| **FM** | Ordre 2 automatique | Non | Non |
| **Wide & Deep** | Linéaire Wide + croisements | Implicites (MLP) | Oui (côté Wide) |
| **DeepFM** | Ordre 2 automatique (FM) | Implicites (MLP) | Non |
| **DCN-v2** | Croisements explicites de degré borné | Implicites (MLP) + Explicites | Non |

## Apprentissage multi-tâches (MMoE et PLE)

Les plateformes réelles n'optimisent presque jamais le CTR seul (le piège à clics génère des clics sans satisfaction). Les systèmes de classement modernes prédisent plusieurs objectifs simultanément — par ex. `pCTR`, `pCVR`, `pLike`, `E[WatchTime]` — à l'aide d'architectures comme **MMoE (*Multi-gate Mixture-of-Experts*)** ou **PLE (*Progressive Layered Extraction*)** afin de partager les représentations tout en évitant le transfert négatif entre tâches conflictuelles. Le classement final combine ces prédictions en un score métier, tel que :

```text
final_score = pCTR^α · (1 + β · E[WatchTime]) · (1 + γ · pLike)
```

## Références

- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *IEEE ICDM 2010*.
- Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792). *DLRS @ RecSys 2016*.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247). *IJCAI 2017*.
- Wang, R., Fu, B., Fu, G., & Wang, M. (2017). [Deep & Cross Network for Ad Click Predictions (DCN)](https://arxiv.org/abs/1708.05123). *ADKDD 2017*.
- Wang, R., Shivanna, R., Cheng, D. Z., et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). *WWW 2021*.
- Ma, J., Zhao, Z., Yi, X., et al. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE)](https://doi.org/10.1145/3219819.3220007). *KDD 2018*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
