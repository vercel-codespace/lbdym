---
sidebar_position: 4
---

# Arquitectura de Servicio Online y Búsqueda Vectorial (ANN)

Un excelente modelo offline genera cero valor si excede el tiempo de espera en producción. Los sistemas de recomendación en producción dividen el trabajo en **tres niveles de velocidad** —Offline, Nearline y Online— para que el cómputo pesado se ejecute con antelación mientras las solicitudes orientadas al usuario se mantienen por debajo de `100 ms`.

## La Arquitectura de Servicio en Tres Niveles

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ NIVEL OFFLINE (Horas / Diario: Spark, Hive, PyTorch / TensorFlow)       │
│  - Entrenar modelos de recuperación y ranking con registros históricos  │
│  - Exportar embeddings de ítems -> construir índice ANN                 │
│  - Calcular tablas ItemCF y características estadísticas de 7d/30d      │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ pesos del modelo e índices              │ características por lotes
                ▼                                         ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│ NIVEL NEARLINE (Segundos:     │         │ CAPA ONLINE DE CARACT. E ÍND. │
│ Kafka + Flink / Streaming)    │────────▶│  - Feature Store (Redis/KV)   │
│  - Actualizar últimos N clics │         │  - Índice ANN (FAISS/Milvus)  │
│  - Actualizar filtro vistos   │         │  - Metadatos e Inventario     │
│  - Indexar ítems recién publ. │         └───────────────┬───────────────┘
└───────────────▲───────────────┘                         │ consulta de baja latencia
                │ eventos de impresión y acción           ▼
┌───────────────┴─────────────────────────────────────────────────────────┐
│ NIVEL DE SERVICIO ONLINE (< 100 ms: Go / C++ / Rust + ONNX / Triton)    │
│  Solicitud -> Feature Fetch -> Recall Paralelo -> Ranking -> Re-ranking │
└─────────────────────────────────────────────────────────────────────────┘
```

### ¿Por Qué Tres Niveles?

- **Offline** gestiona volúmenes masivos de datos (miles de millones de filas, entrenamiento de modelos en GPU, generación de embeddings de todo el catálogo).
- **Nearline** aporta frescura (actualiza la intención del usuario en 1–5 segundos tras un clic e indexa ítems recién creados en cuestión de minutos).
- **Online** se centra exclusivamente en consultas ultrarrápidas, inferencia por lotes y reglas de negocio deterministas.

## Búsqueda Vectorial de Vecinos Más Cercanos Aproximados (ANN)

En la [Recuperación de Dos Torres](../deep-learning/two-tower-retrieval), la torre de usuario produce un vector de dimensión `d` denominado `v_u` (p. ej., `d = 64` o `128`) en tiempo de solicitud, y el sistema busca entre millones de vectores de ítems precalculados `{v_i}`.

La búsqueda exacta por fuerza bruta escala como `O(N · d)` y resulta demasiado lenta con millones de ítems. Los **índices ANN** intercambian una mínima caída en el recall exacto (p. ej., 95%–99% del Top-K por fuerza bruta) por una latencia `10x–1000x` menor.

### Cómo Elegir un Índice ANN

| Tipo de Índice | Cómo Funciona | Fortalezas | Debilidades | Ideal Para |
| --- | --- | --- | --- | --- |
| **Flat (Exacto)** | Producto interno / L2 por fuerza bruta | 100% de recall, cero costo de construcción del índice | Lento por encima de ~100k vectores | Catálogos pequeños (`< 100k` ítems) o evaluación de referencia exacta |
| **IVF-Flat** | Particiones K-means (`nlist`); busca en los `nprobe` clústeres más cercanos | Baja sobrecarga de memoria, fácil de ajustar velocidad vs. recall | Requiere paso de entrenamiento; más lento que HNSW con recall muy alto | Catálogos medianos a grandes (`100k–10M`) |
| **IVF-PQ** | IVF + Product Quantization (comprime vectores en códigos cortos) | Consumo de RAM `4x–16x` menor | Menor recall salvo que se re-puntúe con vectores exactos | Catálogos enormes (`10M–1B`) con presupuestos estrictos de RAM |
| **HNSW** | Grafo de proximidad navegable multicapa | Consultas muy rápidas (`1–5 ms`) y alto recall (`> 98%`) | Mayor uso de RAM; eliminaciones/actualizaciones más lentas | La mayoría de las cargas de recuperación en producción (`100k–50M`) |
| **ScaNN** | Cuantización anisotrópica optimizada para producto interno | Velocidad/recall de última generación para producto interno máximo (MIPS) | Ajuste más especializado | Recuperación por producto punto a gran escala |

### Ejemplo Mínimo de FAISS HNSW (Python)

```python
import faiss
import numpy as np

dim = 64
num_items = 100_000

# Embeddings de ítems precalculados y normalizados en L2 desde la Torre de Ítem
rng = np.random.default_rng(42)
item_vecs = rng.standard_normal((num_items, dim)).astype("float32")
faiss.normalize_L2(item_vecs)

# Construir un índice HNSW usando producto interno (= similitud coseno tras norma L2)
index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 128
index.add(item_vecs)

# Consulta online: buscar los Top-200 ítems para un único embedding de usuario
index.hnsw.efSearch = 64
user_vec = rng.standard_normal((1, dim)).astype("float32")
faiss.normalize_L2(user_vec)

scores, item_ids = index.search(user_vec, 200)
print("Top-5 retrieved item IDs:", item_ids[0][:5])
```

### Consejos Prácticos de ANN

- **Filtrado de Metadatos**: Si los usuarios filtran por `country`, `language` o `in_stock = true`, realiza sobremuestreo en la consulta (p. ej., pide Top-500 antes del posfiltrado) o utiliza búsqueda vectorial filtrada (Milvus, Qdrant, Vespa) para no devolver nunca resultados vacíos.
- **Actualización de Índices en Caliente (Hot-Swap)**: Construye el nuevo índice ANN offline o en un shard sombra, verifica el recall sobre un conjunto de consultas doradas (*golden query set*) e intercambia punteros atómicamente sin bloquear el tráfico en vivo.

## Presupuesto de Latencia y Degradación Elegante

Nunca esperes a una caída en producción para pensar en los timeouts. Asigna **presupuestos y tiempos límite explícitos por etapa**:

| Etapa | P50 Objetivo | Presupuesto de Timeout | Respaldo Si Excede el Tiempo |
| --- | --- | --- | --- |
| Consulta al Feature Store | `5 ms` | `15 ms` | Usar perfil de usuario por defecto/en caché y priors populares |
| Recuperación Multicanal | `15 ms` | `30 ms` | Continuar con los canales de recall que respondieron a tiempo |
| Inferencia de Ranking Fino | `25 ms` | `45 ms` | Recurrir a puntuaciones del ranking grueso o a un GBDT ligero |
| Re-ranking y Filtrado | `8 ms` | `15 ms` | Aplicar deduplicación mínima + devolver los ítems mejor puntuados |
| **Total End-to-End** | **`~55 ms`** | **`100 ms`** | **Servir feed editorial/en tendencia en caché (nunca HTTP 500)** |

### Optimizaciones de Latencia de Alto Impacto

1. **Puntuación de Candidatos por Lotes (Batching)**: Envía los `100` candidatos de una solicitud en una sola llamada matricial por lotes a ONNX Runtime / TensorRT / Triton en lugar de 100 RPCs individuales por ítem.
2. **Compartición de Cómputo del Lado del Usuario**: Calcula las características de la torre de usuario o los embeddings del historial del usuario **una sola vez por solicitud** y luego difúndelos (*broadcast*) entre todos los `M` ítems candidatos en lugar de recalcularlos `M` veces.
3. **Cachear Localmente las Características de Ítems Populares**: Mantén el 5% de los ítems más calientes (que a menudo cubren el 60%–80% del tráfico) en una caché LRU en proceso para reducir drásticamente las QPS hacia Redis.
4. **Disyuntores (Circuit Breakers) y Descarte de Carga**: Ante picos extremos de tráfico, reduce dinámicamente el número de candidatos del ranking fino (p. ej., de `200` a `60`) para proteger la latencia P99 de forma limpia.

## Referencias

- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
- Guo, R., et al. (2020). [Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)](https://arxiv.org/abs/1908.10396). *ICML 2020*.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media.
