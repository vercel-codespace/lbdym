---
sidebar_position: 1
---

# Guía de Implementación End-to-End

Construir un sistema de recomendación en producción rara vez comienza con deep learning. Los equipos exitosos evolucionan su arquitectura en **fases medibles**, lanzando pronto una línea base confiable y actualizando cada etapa solo cuando el volumen de datos y las mejoras en pruebas A/B justifican la complejidad adicional.

## Fase 0: Definir Objetivos e Instrumentar Datos

Antes de escribir código de modelos, establece un registro limpio de eventos y una métrica estrella de negocio.

### 1. Definir Métricas Claras

- **Métrica Estrella (North-Star Metric)**: El resultado principal de negocio (p. ej., GMV por usuario en e-commerce, tiempo diario activo de visualización en video, retención a 7 días en feeds de contenido).
- **Métricas Proxy Online**: Indicadores rápidos para pruebas A/B (CTR, CVR, tasa de finalización, tiempo de permanencia).
- **Métricas de Resguardo (Guardrail Metrics)**: Latencia (P99 < 150 ms), tasa de respuestas vacías, tasa de ocultamientos/reportes y cobertura del catálogo.

### 2. Registrar Impresiones Y Acciones

Un error común de principiante es registrar únicamente los clics. Sin **registros de impresiones** (qué se mostró, en qué orden y con qué versión del modelo), no puedes generar muestras negativas reales ni medir el CTR con precisión.

```json
{
  "request_id": "req_9f8a7c",
  "user_id": "u_10492",
  "scene": "home_feed",
  "timestamp": 1734400215,
  "context": {
    "device": "ios",
    "network": "5g",
    "city": "shanghai"
  },
  "impressions": [
    {"item_id": "i_8821", "position": 1, "recall_source": "item_cf", "score": 0.84},
    {"item_id": "i_3304", "position": 2, "recall_source": "two_tower", "score": 0.79}
  ]
}
```

Une los registros de impresiones con los registros de acciones (`click`, `dwell_ms`, `add_to_cart`, `purchase`, `skip`) mediante `(request_id, user_id, item_id)` para crear conjuntos de entrenamiento sin sesgo.

## Fase 1: Lanzar un MVP Rápido y Confiable (Semanas 1–3)

Objetivo: Pipeline de servicio de extremo a extremo, framework de pruebas A/B y mejora medible frente al ordenamiento aleatorio o cronológico.

```text
Solicitud Usuario ──► API Gateway ──► Servicio Rec
                                        ├── Recall: Popularidad + ItemCF (Redis)
                                        ├── Filtro: Vistos / Sin Stock (Redis)
                                        └── Ranking: Heurística Ponderada / LightGBM
```

1. **Trabajo Offline (Diario/Por Hora)**:
   - Calcular ítems en tendencia o populares por categoría/región (respaldo para usuarios fríos).
   - Calcular listas de similitud **ItemCF** (`item_id -> top 100 similar items`) y escribirlas en Redis.
2. **Servicio Online**:
   - Obtener de Redis los últimos 20 ítems con los que interactuó el usuario.
   - Consultar ítems similares, agregar puntuaciones, filtrar ítems ya vistos y aplicar una diversificación sencilla por categoría.
3. **Pruebas A/B**:
   - Aplicar hash determinista sobre `user_id + experiment_salt` para asignar grupos de Control vs. Tratamiento.
   - Verificar la precisión del registro de eventos con una **prueba A/A** (dos variantes idénticas deben mostrar ~0% de diferencia en las métricas).

## Fase 2: Recuperación Multicanal y Ranking con ML (Meses 1–3)

Una vez que se acumulan registros de interacciones (millones de eventos), actualiza la recuperación y el ranking por separado:

### 1. Recuperación Multicanal

Combina canales de recuperación complementarios en paralelo (cada uno devolviendo entre 100 y 300 ítems):

- **Recuperación Colaborativa**: ItemCF / Swing / embeddings ALS.
- **Recuperación Neuronal**: Modelo de Dos Torres indexado en FAISS o Milvus (búsqueda ANN).
- **Recuperación de Contenido y Frescura**: Coincidencia por etiquetas/categoría e ítems recientes de alta velocidad para el arranque en frío.

### 2. Feature Store y Servicio de Ranking

Mantén características consistentes entre el entrenamiento offline y el servicio online (el **desajuste entre entrenamiento y servicio** o *training–serving skew* es el principal asesino silencioso de la precisión en RecSys):

| Grupo de Características | Ejemplos | Almacenamiento Típico | Cadencia de Actualización |
| --- | --- | --- | --- |
| **Perfil de Usuario** | Rango de edad, nivel de actividad, categorías principales | Redis / DynamoDB | Diaria / Por hora |
| **Comportamiento en Tiempo Real** | Últimos 50 item IDs clicados, omisiones recientes | Redis / estado Flink | Segundos |
| **Características del Ítem** | Precio, categoría, CTR histórico de 7 días, embedding | Redis / Feature Store | Minutos / Por hora |
| **Características de Contexto** | Dispositivo, SO, hora del día, red | Carga útil de solicitud | Por solicitud |

Empieza el Ranking Fino con **LightGBM / XGBoost** (rápidos de entrenar, línea base tabular sólida) antes de migrar a **DeepFM / DCN-v2 / DIN** cuando la cardinalidad de IDs dispersos y las señales secuenciales crezcan de forma considerable.

### Esqueleto Mínimo de Servicio Online (Python)

```python
async def recommend(user_id: str, scene: str, top_k: int = 20) -> list[str]:
    # 1. Obtener estado e historial del usuario en tiempo real
    user_ctx = await feature_store.get_user_features(user_id)
    seen_items = await feature_store.get_seen_items(user_id)

    # 2. Recuperación multicanal en paralelo
    candidates = await merge_recall_channels(
        item_cf_recall(user_ctx["recent_clicks"], limit=150),
        two_tower_ann_recall(user_ctx["embedding"], limit=150),
        fresh_content_recall(user_ctx["preferred_tags"], limit=50),
    )

    # 3. Filtrar ítems inválidos / vistos / no disponibles
    valid_candidates = [
        item for item in candidates
        if item.id not in seen_items and item.is_available
    ]

    # 4. Ranking fino (inferencia del modelo por lotes)
    features = await feature_store.build_ranking_features(user_ctx, valid_candidates)
    preds = await ranking_model.predict_batch(features)  # devuelve pCTR, pCVR, etc.

    # 5. Fusión de puntuación de negocio + re-ranking de diversidad
    scored = [
        (item, fuse_score(pred))
        for item, pred in zip(valid_candidates, preds)
    ]
    return rerank_with_mmr_and_rules(scored, top_k=top_k)
```

## Fase 3: Streaming en Tiempo Real e Iteración Continua

A gran escala, pasa de pipelines diarios por lotes a bucles de retroalimentación casi en tiempo real:

- **Pipeline de Características en Streaming** (Kafka → Flink → Redis): Actualiza secuencias de comportamiento de usuario y contadores de clics de ítems en segundos.
- **Entrenamiento Online / Incremental**: Actualiza los pesos del modelo de ranking cada hora (o continuamente) para capturar tendencias repentinas y ofertas relámpago.
- **Optimización Multitarea y por Lista (Listwise)**: Evoluciona de CTR monotarea a ranking multitarea MMoE/PLE y re-ranking consciente del contexto.

## Errores Comunes en Producción

- **Desajuste Entrenamiento–Servicio (Training–Serving Skew)**: Registra siempre instantáneas de características online en tiempo de servicio y entrena directamente sobre las características registradas siempre que sea posible.
- **Fuga de Datos (Data Leakage)**: Nunca utilices estadísticas futuras (p. ej., CTR global de 30 días de un ítem calculado sobre el periodo de prueba) como características de entrenamiento; utiliza siempre uniones temporales exactas (*point-in-time joins*) estrictamente acotadas por ventana temporal.
- **Bucles de Retroalimentación y Colapso de Popularidad**: Reserva una porción dedicada del 2%–5% del tráfico de exploración para ítems recientes y de cola larga.

## Referencias

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
