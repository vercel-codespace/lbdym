---
sidebar_position: 1
---

# Métricas de Evaluación

Evaluar un algoritmo de recomendación requiere ir más allá de una única puntuación de precisión. Las métricas offline guían la iteración rápida de modelos, mientras que las pruebas A/B en línea validan el impacto real en los usuarios.

## Métricas Offline de Recuperación y Ranking Top-K

Supongamos que el sistema produce una lista ordenada Top-K de recomendaciones `L_K` para el usuario `u`, y que `G_u` es el conjunto de ítems relevantes reservados (held-out) para el usuario `u`.

### Precision@K y Recall@K

- **Precision@K**: Fracción de los ítems recomendados en el Top-K que son relevantes.
  ```text
  Precision@K = |L_K ∩ G_u| / K
  ```
- **Recall@K**: Fracción de todos los ítems relevantes capturados en la lista Top-K.
  ```text
  Recall@K = |L_K ∩ G_u| / |G_u|
  ```
  *Recall@K (a menudo con K = 50, 100 o 500) es la métrica offline principal para la etapa de **Recuperación**.*

### NDCG@K (Normalized Discounted Cumulative Gain)

Precision y Recall ignoran **en qué posición** aparecen los ítems relevantes dentro de la lista Top-K. **NDCG@K** premia colocar ítems altamente relevantes cerca de la parte superior aplicando un descuento logarítmico por posición:

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

donde `IDCG@K` es el máximo DCG@K posible obtenido mediante un ordenamiento ideal.

### MRR (Mean Reciprocal Rank)

Mide cuán pronto aparece el **primer** ítem relevante en la lista ordenada:

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

Resulta útil para recomendaciones similares a búsqueda donde lo más importante es encontrar rápidamente una coincidencia exacta.

## Métricas Offline de CTR y Calibración

Para modelos de ranking fino que predicen probabilidades (como CTR o CVR):

- **AUC (ROC-AUC)**: Probabilidad de que un par positivo elegido al azar reciba una puntuación mayor que un par negativo elegido al azar. Mide la calidad global de ordenamiento en todas las solicitudes.
- **GAUC (Group AUC)**: Calcula el AUC **por usuario** y toma un promedio ponderado (ponderado por impresiones o clics). Dado que el ranking ocurre *dentro* del feed de un solo usuario, **GAUC se correlaciona mucho mejor con el CTR online que el AUC global**.
- **LogLoss (Entropía Cruzada Binaria)**: Mide la calibración de probabilidades, algo crítico cuando el CTR predicho se multiplica por pujas en publicidad (`eCPM = pCTR · bid`) o se combina entre múltiples tareas.

## Métricas Más Allá de la Precisión

Optimizar únicamente la relevancia suele colapsar las recomendaciones en ítems repetitivos y populares. Supervisa estas métricas de resguardo junto con la precisión:

- **Cobertura de Catálogo (Catalog Coverage)**: Porcentaje de ítems únicos del catálogo recomendados al menos a un usuario.
- **Diversidad Intralista (ILD, Intra-List Diversity)**: Disimilitud promedio por pares entre los ítems de una misma lista de recomendaciones.
- **Novedad / Exposición de Cola Larga**: Frecuencia con la que ítems no masivos o recientes reciben impresiones.

## Pruebas A/B en Línea

Las métricas offline sufren de **sesgo de exposición** (solo se observa retroalimentación sobre los ítems que el modelo previo en producción decidió mostrar). Todo cambio importante debe validarse mediante pruebas A/B aleatorizadas en línea:

- **Interacción a corto plazo**: CTR, Tasa de Conversión (CVR), Tiempo Promedio de Permanencia (Dwell Time), Tasa de Finalización.
- **Salud a largo plazo**: Usuarios Activos Diarios/Semanales (DAU/WAU), Retención de Usuarios, Ingreso por Usuario (ARPU), tasas de cancelación de suscripción u ocultamiento.
- **Métricas de resguardo del sistema**: Latencia P99, tasa de errores y costo de cómputo por cada mil solicitudes (presupuesto de QPS).

## Referencias

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
