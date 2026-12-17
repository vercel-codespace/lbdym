---
sidebar_position: 2
---

# Ranking CTR y Cruce de Características

Una vez que la recuperación reduce millones de ítems a unos pocos cientos de candidatos, la etapa de **Ranking Fino** predice probabilidades precisas de interacción —como la Tasa de Clics (**CTR**), la Tasa de Conversión (**CVR**) o el tiempo de visualización esperado— usando características ricas de usuario, ítem y contexto.

## Por Qué Importa el Cruce de Características

En los datos tabulares de recomendación, la mayoría de las características son categóricas dispersas de alta cardinalidad (`user_id`, `item_id`, `category`, `city`, `hour_of_day`). Las características individuales son predictores débiles; las **combinaciones (cruces)** concentran la señal real, por ejemplo, `device=mobile AND hour=22 AND category=short_video`.

## Evolución de los Modelos de Ranking

### 1. Regresión Logística (LR) y Cruces Manuales

Los modelos lineales sobre características dispersas one-hot son rápidos e interpretables, pero requieren una ingeniería manual tediosa para crear cruces por pares y no logran generalizar a combinaciones de características no vistas.

### 2. Máquinas de Factorización (FM)

FM modela automáticamente todas las interacciones de características de 2.º orden asignando a cada característica `i` un vector embedding denso `v_i ∈ R^k`:

```text
y_hat = w_0 + Σ_i w_i · x_i + Σ_i Σ_{j > i} dot(v_i, v_j) · x_i · x_j
```

Incluso si dos características nunca coincidieron durante el entrenamiento, su interacción aún puede estimarse a través de sus embeddings aprendidos. Además, la suma por pares se reformula en tiempo **O(k · n)** en lugar de `O(k · n^2)`.

### 3. Wide & Deep

Introducido por Google Play, **Wide & Deep** entrena conjuntamente dos componentes:

- **Wide (Memorización)**: Un modelo lineal sobre características crudas y cruces diseñados a mano que memoriza reglas específicas de coocurrencia.
- **Deep (Generalización)**: Una capa de embeddings + MLP que generaliza hacia combinaciones de características no vistas.

```text
p(click | x) = σ( W_wide^T [x, cross(x)] + W_deep^T a^(L) + b )
```

### 4. DeepFM

**DeepFM** sustituye el componente Wide diseñado manualmente por una **capa FM** que **comparte exactamente los mismos embeddings de características** con el MLP profundo. Esto elimina la ingeniería manual de cruces mientras captura de extremo a extremo interacciones no lineales tanto de bajo orden (2.º orden) como de alto orden.

### 5. Deep & Cross Network (DCN / DCN-v2)

Los MLP estándar son sorprendentemente ineficientes para aprender cruces multiplicativos de características (`x_1 · x_2 · x_3`). **DCN** introduce **Capas de Cruce (Cross Layers)** explícitas junto a un MLP profundo:

```text
x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
```

Cada capa incrementa en 1 el grado polinómico de las interacciones de características, proporcionando cruces explícitos de grado acotado con una sobrecarga baja de parámetros.

## Comparación de Modelos

| Modelo | Memorización / Bajo Orden | Interacciones de Alto Orden | ¿Requiere Cruces Manuales? |
| --- | --- | --- | --- |
| **LR** | Lineal + cruces manuales | No | Sí |
| **FM** | 2.º orden automático | No | No |
| **Wide & Deep** | Lineal Wide + cruces | Implícitas (MLP) | Sí (lado Wide) |
| **DeepFM** | 2.º orden automático (FM) | Implícitas (MLP) | No |
| **DCN-v2** | Cruces explícitos de grado acotado | Implícitas (MLP) + Explícitas | No |

## Aprendizaje Multitarea (MMoE y PLE)

Las plataformas reales rara vez optimizan únicamente el CTR (el clickbait obtiene clics sin satisfacción). Los sistemas de ranking modernos predicen múltiples objetivos de forma simultánea —p. ej., `pCTR`, `pCVR`, `pLike`, `E[WatchTime]`— utilizando arquitecturas como **MMoE (Multi-gate Mixture-of-Experts)** o **PLE (Progressive Layered Extraction)** para compartir representaciones mientras evitan la transferencia negativa entre tareas en conflicto. El ranking final combina las predicciones en una puntuación de negocio, como:

```text
final_score = pCTR^α · (1 + β · E[WatchTime]) · (1 + γ · pLike)
```

## Referencias

- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *IEEE ICDM 2010*.
- Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792). *DLRS @ RecSys 2016*.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247). *IJCAI 2017*.
- Wang, R., Fu, B., Fu, G., & Wang, M. (2017). [Deep & Cross Network for Ad Click Predictions (DCN)](https://arxiv.org/abs/1708.05123). *ADKDD 2017*.
- Wang, R., Shivanna, R., Cheng, D. Z., et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). *WWW 2021*.
- Ma, J., Zhao, Z., Yi, X., et al. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE)](https://doi.org/10.1145/3219819.3220007). *KDD 2018*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
