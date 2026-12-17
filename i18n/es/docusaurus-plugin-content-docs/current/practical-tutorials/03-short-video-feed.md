---
sidebar_position: 3
---

# Feed de Video Corto y Contenido

Los feeds de video corto a pantalla completa (como TikTok, YouTube Shorts o Instagram Reels) operan en un **entorno inmersivo sin consultas explícitas**. Cada deslizamiento proporciona retroalimentación implícita inmediata —duración de visualización, repeticiones, me gusta, comentarios, compartidos u omisiones instantáneas—, lo que exige una adaptación ultrarrápida y un equilibrio cuidadoso del ecosistema de creadores.

## Por Qué el Video Corto Difiere de los Feeds Tradicionales

- **Inmersión Implícita de Ítem Único**: Los usuarios no eligen de una cuadrícula de miniaturas; el sistema decide exactamente el siguiente video, haciendo que el **tiempo de permanencia** y la **velocidad de omisión** sean mucho más informativos que los clics binarios.
- **Subidas Nuevas de Alta Frecuencia**: Millones de videos nuevos llegan a diario con cero historial de interacciones, por lo que la asignación de tráfico de arranque en frío determina directamente la retención de creadores.
- **Compromisos Multiobjetivo**: Maximizar solo el tiempo bruto de visualización sesga hacia videos excesivamente largos o clickbait; las plataformas saludables optimizan conjuntamente finalización, me gusta, seguimientos, compartidos y baja retroalimentación negativa («No me interesa» / deslizamiento rápido).

## Arquitectura End-to-End para Video Corto

```text
                 ┌─────────────────────────────────────────┐
                 │ Flujo de Eventos en Tiempo Real         │
                 │ (Kafka/Flink: play_ms, finish, like,    │
                 │  fast_skip)                             │
                 └───────────────────┬─────────────────────┘
                                     ▼
Deslizamiento ──► Recall (500+) ──► Ranking Grueso (200) ──► Ranking Fino Multitarea (50) ──► Re-rank (Top 6-10)
                  ├── Dos Torres ANN                         ├── pFinish                      ├── Dispersión Autor/Tema
                  ├── ItemCF / Swing                         ├── E[WatchTime]                 ├── Inyección Tráfico Nuevo
                  ├── Grafo de Seguidos                      ├── pLike / pShare / pFollow     └── Filtro Video Duplicado
                  └── Pool Arranque en Frío                  └── pFastSkip (negativo)
```

## Soluciones Técnicas Clave

### 1. Eliminar el Sesgo de Duración del Video en el Tiempo de Visualización

Predecir segundos brutos de visualización hace que los modelos favorezcan sistemáticamente videos de 3 minutos sobre videos de 15 segundos, incluso cuando el video más corto genera mucha mayor interacción. Los métodos comunes de eliminación de sesgo en producción incluyen:

- **Cuantiles Agrupados por Duración (D2Q)**: Agrupar los videos por rangos de duración (p. ej., 0–15 s, 15–30 s, 30–60 s, 60 s+) y predecir el **percentil de tiempo de visualización dentro del grupo** en lugar de los segundos brutos.
- **Objetivos Conjuntos de Finalización + Tiempo de Reproducción**: Combinar `pFinish` (¿vio el usuario >= 90%?) con la duración de visualización normalizada.

### 2. Ranking Fino Multitarea y Fusión de Puntuaciones

Utiliza **MMoE** o **PLE** para predecir 5–8 señales simultáneamente a partir de representaciones compartidas de video, usuario y secuencia en tiempo real:

```text
final_score =
    w_time   · normalized_watch_time
  + w_finish · pFinish
  + w_like   · pLike
  + w_share  · pShare
  + w_follow · pFollow
  - w_skip   · pFastSkip
  - w_neg    · pNotInterested
```

Los pesos `(w_time, w_finish, ...)` se ajustan mediante **optimización de caja negra (p. ej., Optimización Bayesiana / CMA-ES)** directamente contra pruebas A/B online de retención y duración de sesión, en lugar de intuición manual.

### 3. Pool de Tráfico Escalonado para el Arranque en Frío de Nuevos Videos

Para mantener motivados a los creadores y descubrir contenido viral rápidamente, las plataformas de video corto operan un **pool de tráfico por etapas**:

1. **Pool Semilla Inicial (200–500 impresiones)**: Empareja un video recién subido mediante embeddings de contenido multimodal (fotogramas, audio, transcripción ASR, hashtags) con una audiencia de prueba pequeña y relevante.
2. **Evaluación de Puerta de Calidad**: Mide la tasa temprana de finalización, la tasa de omisión rápida y la tasa de interacción frente a líneas base ajustadas por duración.
3. **Promoción Progresiva**: Los videos que superan el umbral ascienden a pools más grandes (5k → 50k → 500k+ impresiones) e ingresan automáticamente en los índices de recuperación colaborativa.

### 4. Adaptación de Sesión en Tiempo Real

En video corto, el estado de ánimo de un usuario cambia en 30 segundos. Mantén una **secuencia móvil de sesión en tiempo real** (últimos 20–50 videos reproducidos, ratios de visualización y omisiones) actualizada mediante pipelines de streaming en 1–3 segundos, para que la siguiente recarga refleje de inmediato el ánimo actual del usuario y se aleje rápido de los temas que deslizó de inmediato.

## Re-ranking y Resguardos del Ecosistema

- **Control de Fatiga de Autor y Tema**: Nunca muestres dos videos consecutivos del mismo creador ni con exactamente el mismo sonido de fondo; limita cualquier categoría individual dentro de una ventana deslizante de 10 videos.
- **Filtro de Bloom / Deduplicación de Historial**: Evita estrictamente repetir videos ya vistos entre sesiones.
- **Puerta de Calidad y Seguridad de Contenido**: Filtra contenido que infrinja políticas, de baja resolución o con marcas de agua antes del ranking fino.

## Referencias

- Zhao, Z., Hong, L., Wei, L., et al. (2019). [Recommending What Video to Watch Next: A Multitask Ranking System](https://doi.org/10.1145/3298689.3346997). *ACM RecSys 2019*.
- Zhan, R., Pei, C., Su, Q., et al. (2022). [Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation (D2Q)](https://doi.org/10.1145/3534678.3539092). *KDD 2022*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
