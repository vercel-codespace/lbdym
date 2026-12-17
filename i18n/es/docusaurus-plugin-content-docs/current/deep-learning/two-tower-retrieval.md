---
sidebar_position: 1
---

# Recuperación de Dos Torres (Two-Tower)

La arquitectura de **Dos Torres (Two-Tower / Dual Encoder)** es el modelo estándar de deep learning para la etapa de **recuperación (generación de candidatos)** a gran escala. Generaliza la Factorización de Matrices codificando características ricas de usuario, contexto e ítem mediante dos redes neuronales separadas.

## Arquitectura

```text
Características de Usuario y Contexto     Características del Ítem
(user ID, historial, dispositivo, hora)   (item ID, categoría, texto, creador)
                │                                         │
                ▼                                         ▼
       ┌─────────────────┐                       ┌─────────────────┐
       │ Torre de Usuario│                       │  Torre de Ítem  │
       │(Embeddings+MLP) │                       │(Embeddings+MLP) │
       └─────────────────┘                       └─────────────────┘
                │                                         │
                ▼                                         ▼
        Vector Usuario u ∈ R^d                     Vector Ítem v ∈ R^d
                └───────────────► dot(u, v) ◄─────────────┘
                               (o coseno / τ)
```

Dado que las dos torres interactúan **únicamente** en el producto escalar (o similitud coseno) final, el sistema puede desacoplar la indexación offline del servicio online:

1. **Offline**: Se calculan los embeddings de ítem `v_i` para todo el catálogo y se indexan en un almacén vectorial de **Vecinos Más Cercanos Aproximados (ANN)** (p. ej., FAISS, ScaNN, HNSW o Milvus).
2. **Online**: Ante una solicitud, se ejecuta **solo la Torre de Usuario** una vez para producir `u`, y luego se consulta el índice ANN para obtener los Top-K vectores de ítems más cercanos en cuestión de milisegundos.

## Entrenamiento con Sampled Softmax y Negativos dentro del Lote

Entrenar una softmax sobre millones de ítems en cada paso es computacionalmente prohibitivo. Los modelos de Dos Torres suelen utilizar **muestreo negativo dentro del lote (in-batch negative sampling)**:

- Para un mini-lote de `B` pares positivos `(u_1, v_1), ..., (u_B, v_B)`, cada ítem `v_j` (`j ≠ i`) del mismo lote actúa como ejemplo negativo para el usuario `u_i`.
- Se calcula la matriz de similitud `B × B` definida como `S[i, j] = cos(u_i, v_j) / τ`, donde `τ` es un hiperparámetro de temperatura (p. ej., `0.05`–`0.2`).
- Se aplica la pérdida de entropía cruzada para que las entradas de la diagonal `(i, i)` maximicen la probabilidad.

### Corrección LogQ para el Sesgo de Muestreo

Los negativos dentro del lote se muestrean de forma natural proporcionalmente a la popularidad del ítem (los ítems más populares aparecen en más lotes). Sin corrección, los ítems populares resultan penalizados en exceso como negativos. La **corrección LogQ** ajusta los logits durante el entrenamiento:

```text
logit_corrected(u, i) = sim(u, i) / τ - log(P(i))
```

donde `P(i)` es la probabilidad de muestreo estimada del ítem `i` en el flujo de entrenamiento. En tiempo de servicio, se elimina la corrección `- log(P(i))` (o se ajusta si se desea atenuar la popularidad).

## Compromisos Clave de Ingeniería

- **Sin Cruces Tempranos de Características**: Dado que las características de usuario e ítem no pueden cruzarse antes del producto escalar final, los modelos de Dos Torres no pueden capturar interacciones de grano fino como «el usuario hizo clic en esta misma marca hace 5 minutos». Eso se deja para la etapa de **Ranking Fino**.
- **Negativos Difíciles (Hard Negatives)**: Los negativos puramente aleatorios o dentro del lote suelen ser demasiado fáciles de distinguir. Mezclar **negativos difíciles** (p. ej., ítems impresos al usuario pero no clicados, o ítems moderadamente similares) afila la frontera de decisión, aunque abusar de falsos negativos puede perjudicar el recall.
- **Selección del Índice ANN**:
  - **IVF-PQ**: Eficiente en memoria para cientos de millones de vectores.
  - **HNSW**: Muy alto recall y baja latencia cuando el presupuesto de memoria lo permite.

## Referencias

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., Yang, J., Hong, L., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW)](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
