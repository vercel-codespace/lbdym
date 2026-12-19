---
sidebar_position: 6
---

# Glosario de Términos

## Primeros conceptos

Ponlos en práctica con el [ejercicio de Alice](./first-recommendations).

| Término | Significado en la tienda |
| --- | --- |
| Usuario | La persona que recibe las recomendaciones, en este caso Alice. |
| Ítem y catálogo | Un producto, como un reloj GPS, es un ítem. Todos los productos forman el catálogo. |
| Interacción | Una acción sobre un producto, como el clic de Alice en los calcetines de trail. |
| Característica | Un dato que ayuda a predecir, como la categoría o el precio de unas zapatillas. |
| Candidato | Un producto que se considera recomendar. El reloj es uno de los cuatro candidatos. |
| Puntuación | Un número para ordenar los candidatos. El gel obtiene 3 puntos por los clics en común. |
| Top-K | Los primeros K productos de la lista. Sin puntos extra, el Top-2 lo forman el gel y el reloj. |
| Modelo y entrenamiento | Un modelo predice resultados, como los clics. Durante el entrenamiento aprende con ejemplos anteriores cuánto pesa cada pista. |

## Pipeline y Arquitectura de Servicio

- **Recuperación (Retrieval / Recall / Generación de Candidatos)**: Primera etapa de un embudo de recomendación que reduce rápidamente millones de ítems del catálogo a unos pocos cientos de candidatos relevantes bajo estrictos presupuestos de latencia. Ver [Recuperación de Dos Torres](./deep-learning/two-tower-retrieval).
- **Ranking Grueso (Coarse Ranking / Pre-Ranking)**: Etapa ligera opcional entre la recuperación y el ranking fino que poda los resultados de recuperación multicanal (p. ej., de 2,000 a 200) utilizando modelos rápidos antes de invocar redes neuronales pesadas.
- El **ranking fino** usa datos detallados de cada candidato y del usuario para estimar la [probabilidad de clic](./deep-learning/ctr-ranking) o el tiempo de visualización esperado.
- **Re-ranking**: Etapa final que optimiza **la lista de salida completa** de forma conjunta en lugar de puntuar ítems de manera independiente, aplicando diversidad (MMR/DPP), deduplicación, dispersión por autor/categoría y reglas de negocio. Ver [Arranque en Frío y Re-ranking](./evaluation-and-serving/cold-start-and-reranking).
- **ANN (Approximate Nearest Neighbor / Vecinos Más Cercanos Aproximados)**: Algoritmos de búsqueda vectorial (como **HNSW** e **IVF-PQ**, implementados en FAISS o Milvus) que encuentran en milisegundos los embeddings de ítems casi más cercanos sin recorrer todo el catálogo.
- **Feature Store (Almacén de Características)**: Capa centralizada de almacenamiento y servicio (que suele combinar almacenes offline con bases en línea de baja latencia como Redis) que sirve características consistentes de usuario, ítem y tiempo real tanto a los trabajos de entrenamiento como a la inferencia online.
- **Desajuste entre Entrenamiento y Servicio (Training–Serving Skew)**: Discrepancia entre cómo se calculan las características durante el entrenamiento offline del modelo frente al servicio online, lo que suele provocar fuertes caídas en las métricas al pasar a producción.
- **Unión Temporal Exacta (Point-in-Time Join)**: Unión de características históricas a un evento de entrenamiento utilizando únicamente los valores de características que existían *estrictamente antes* de la marca de tiempo del evento, evitando así la fuga de datos.

## Datos, Retroalimentación y Sesgos

- **Retroalimentación Explícita (Explicit Feedback)**: Calificaciones o preferencias directas del usuario (p. ej., 1–5 estrellas, pulgar arriba/abajo). Gran claridad, pero muy dispersa.
- **Retroalimentación Implícita (Implicit Feedback)**: Señales pasivas de comportamiento (clics, vistas, tiempo de permanencia, añadir al carrito, compras, omisiones). Abundante, pero ruidosa: la ausencia de un clic no siempre implica desagrado.
- Una **impresión** se registra al mostrar un artículo en una posición concreta de la pantalla. Alice podría pasarlo por alto, así que la falta de un clic dice poco sobre sus gustos.
- **Negativo Difícil (Hard Negative)**: Ejemplo negativo de entrenamiento que se parece superficialmente a los ítems positivos (p. ej., un ítem que el usuario vio pero ignoró, o un ítem de la misma categoría) y obliga al modelo a aprender fronteras de decisión más precisas.
- **Negativos dentro del Lote (In-Batch Negatives)**: Técnica de entrenamiento para modelos de Dos Torres en la que los ítems positivos de otros usuarios en el mismo mini-lote se reutilizan como muestras negativas, evitando el costoso cálculo de softmax sobre todo el catálogo.
- **Corrección LogQ**: Restar `log(P(item))` a los logits de entrenamiento durante el muestreo negativo dentro del lote para evitar que los ítems populares sean penalizados en exceso como negativos.
- **Dispersión de Datos (Data Sparsity)**: Condición en la que los usuarios interactúan solo con una mínima fracción de todos los ítems disponibles (a menudo matrices de interacción con >99.9% de celdas vacías), haciendo poco frecuente el solapamiento directo.
- **Arranque en Frío (Cold Start)**: El desafío de generar buenas recomendaciones para usuarios completamente nuevos (sin historial) o ítems nuevos (sin interacciones todavía). Ver [Arranque en Frío y Re-ranking](./evaluation-and-serving/cold-start-and-reranking).
- **Sesgo de Exposición (Exposure Bias)**: Sesgo de retroalimentación causado por observar únicamente las reacciones de los usuarios ante los ítems que el recomendador previo en producción decidió mostrar.
- **Sesgo de Selección de Muestras (Sample Selection Bias, SSB)**: Desajuste de distribución entre entrenamiento y servicio; por ejemplo, entrenar un modelo de CVR solo sobre ítems clicados mientras se sirve sobre todos los ítems impresos.
- **Sesgo de Duración (Duration Bias)**: En feeds de video, la tendencia de los modelos de tiempo de visualización bruto a favorecer sistemáticamente los videos más largos frente a videos más cortos con mayor interacción.
- **Fuga de Datos / Características (Data / Feature Leakage)**: Incluir accidentalmente información futura (señales registradas después del evento objetivo) en las características de entrenamiento, produciendo métricas offline infladas que se desploman en producción.

## Algoritmos y Conceptos de Modelado

- **Filtrado Colaborativo (Collaborative Filtering, CF)**: Predicción de preferencias únicamente a partir de patrones de interacción usuario–ítem, sin metadatos de los ítems. Incluye **UserCF** (usuarios similares) e **ItemCF** (ítems similares). Ver [Filtrado Colaborativo](./fundamentals/collaborative-filtering).
- **IUF (Inverse User Frequency / Frecuencia Inversa de Usuario)**: Penalización de ponderación (`1 / log(1 + |H(u)|)`) que reduce el peso de los usuarios hiperactivos para que sus clics ruidosos no distorsionen las puntuaciones de similitud entre ítems.
- **Embedding (Factor Latente)**: Vector numérico denso y de baja dimensión que representa a un usuario, ítem o característica categórica de modo que las entidades semántica o conductualmente similares queden próximas en el espacio vectorial.
- **Factorización de Matrices (Matrix Factorization, MF)**: Factorización de una matriz dispersa de interacción usuario–ítem en matrices de embeddings de bajo rango para usuarios e ítems mediante **SGD**, **ALS** (Alternating Least Squares) o **BPR** (Bayesian Personalized Ranking). Ver [Factorización de Matrices](./fundamentals/matrix-factorization).
- **Dos Torres (Two-Tower / Dual Encoder)**: Modelo neuronal de recuperación con subredes separadas para Usuario e Ítem que interactúan únicamente a través de un producto escalar o similitud coseno final, permitiendo la indexación ANN offline.
- **Cruce de Características (Feature Crossing)**: Combinación de dos o más características (p. ej., `device × hour × category`) para capturar señales de interacción no lineales. Automatizado por modelos como **FM**, **DeepFM** y **DCN**.
- **Atención al Objetivo (Target Attention, DIN)**: Cálculo dinámico de pesos de atención sobre la secuencia histórica de comportamiento del usuario condicionado al ítem candidato actual, de modo que solo se activen las acciones pasadas relevantes. Ver [Recomendación Secuencial](./deep-learning/sequential-recommendation).
- **Aprendizaje Multitarea (Multi-Task Learning, MTL)**: Entrenamiento de una sola red para predecir múltiples objetivos simultáneamente (p. ej., `pCTR`, `pCVR`, `pLike`, tiempo de visualización) usando arquitecturas como **MMoE**, **PLE** o **ESMM**.
- **Bandido Contextual (Contextual Bandit)**: Algoritmos de aprendizaje en línea (como **LinUCB** y **Thompson Sampling**) que equilibran la *explotación* (mostrar ganadores conocidos) con la *exploración* (probar ítems inciertos o nuevos) condicionados al contexto del usuario.
- **MMR (Maximal Marginal Relevance / Relevancia Marginal Máxima)**: Algoritmo voraz de re-ranking que selecciona el siguiente ítem equilibrando la relevancia para el usuario frente a la similitud (redundancia) con los ítems ya seleccionados.
- **DPP (Determinantal Point Process / Proceso Puntual Determinantal)**: Modelo probabilístico que utiliza determinantes de matrices kernel para seleccionar un subconjunto de ítems que sea simultáneamente de alta calidad y globalmente diverso.
- **D2Q (Duration-Deconfounded Quantile)**: Eliminación del sesgo en la predicción del tiempo de visualización de videos agrupando los videos por duración y prediciendo cuantiles de tiempo de visualización dentro de cada grupo en lugar de segundos brutos.

## Métricas y KPIs de Negocio

- **CTR (Click-Through Rate / Tasa de Clics)**: `Clicks / Impressions`. Mide con qué frecuencia los ítems mostrados atraen clics.
- **CVR (Conversion Rate / Tasa de Conversión)**: `Conversions / Clicks`. Mide con qué frecuencia los ítems clicados conducen a una compra o acción objetivo.
- **CTCVR (Click-Through & Conversion Rate)**: `Conversions / Impressions = CTR × CVR`. Tasa de conversión de extremo a extremo desde la impresión hasta la compra.
- **GMV (Gross Merchandise Value / Valor Bruto de Mercancía)**: Valor monetario total de las ventas tramitadas en una plataforma de comercio electrónico durante un periodo.
- **eCPM (Effective Cost Per Mille / Costo Efectivo por Mil)**: Ingreso esperado por cada 1,000 impresiones de anuncios (`eCPM = pCTR × bid × 1000` para anuncios CPC).
- **Tiempo de Permanencia (Dwell Time)**: Tiempo que un usuario pasa leyendo un artículo, viendo una página o reproduciendo un video tras hacer clic o deslizar hacia él.
- **Tasa de Finalización (Completion Rate)**: Porcentaje de reproducciones de video vistas hasta el final (o por encima de un umbral como el 90%).
- **Precision@K / Recall@K**: Métricas offline de precisión Top-K: Precision@K mide la proporción de ítems recomendados que son relevantes; Recall@K mide la proporción de todos los ítems relevantes capturados en la lista Top-K. Ver [Métricas de Evaluación](./evaluation-and-serving/evaluation-metrics).
- **NDCG@K (Normalized Discounted Cumulative Gain)**: Métrica de ranking sensible a la posición que premia colocar ítems altamente relevantes cerca de la parte superior de una lista Top-K.
- **MRR (Mean Reciprocal Rank)**: Promedio de `1 / rank` del *primer* ítem relevante entre los usuarios.
- El **AUC** mide con qué frecuencia un artículo que recibió un clic supera en puntuación a otro que se mostró y no recibió ninguno. Los empates cuentan como medio acierto. El **GAUC** obtiene la media de los AUC calculados por grupo, a menudo por usuario.
- La **pérdida logarítmica (LogLoss o entropía cruzada binaria)** penaliza más los errores cometidos con mucha confianza. Cuanto menor sea, mejor.
- **Cobertura de Catálogo e ILD**: Métricas del ecosistema más allá de la precisión que miden qué fracción de los ítems del catálogo recibe impresiones (**Cobertura**) y qué tan variados son los ítems dentro de una misma lista de recomendaciones (**Diversidad Intralista / ILD**).
- **Prueba A/B y Prueba A/A**: Experimentos en línea aleatorizados que comparan un algoritmo de tratamiento contra una línea base de control con tráfico real (**A/B**), o que comparan dos variantes idénticas para validar la división del tráfico y la precisión del registro de eventos (**A/A**).
