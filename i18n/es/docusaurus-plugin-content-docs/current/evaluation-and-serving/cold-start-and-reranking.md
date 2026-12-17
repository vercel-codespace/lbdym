---
sidebar_position: 2
---

# Arranque en Frío y Re-ranking

Incluso los modelos de recuperación y ranking más sólidos enfrentan dos desafíos recurrentes en producción: tomar buenas decisiones cuando faltan datos históricos (**arranque en frío**) y ensamblar una página final coherente (**re-ranking**).

## Cómo Abordar el Problema del Arranque en Frío

El arranque en frío (cold start) aparece en dos formas distintas:

### 1. Arranque en Frío de Nuevos Usuarios

Un usuario completamente nuevo no tiene historial de interacciones. Las estrategias de mitigación eficaces incluyen:

- **Respaldos Contextuales y de Popularidad**: Servir ítems popularmente globales o en tendencia segmentados por contexto grueso (país, idioma, dispositivo, hora del día, origen de referencia).
- **Preferencias de Bienvenida (Onboarding)**: Pedir a los nuevos usuarios que elijan 3–5 temas o creadores durante el registro para sembrar un perfil inicial basado en contenido.
- **Bucles Rápidos de Retroalimentación en Tiempo Real**: Actualizar características basadas en sesión en cuestión de segundos tras los primerísimos clics u omisiones del usuario para que el feed se adapte durante la misma visita.

### 2. Arranque en Frío de Nuevos Ítems

Un artículo, video o producto recién publicado tiene cero clics, lo que hace que los modelos colaborativos lo ignoren indefinidamente.

- **Embeddings de Contenido**: Inicializar representaciones de ítems a partir de codificadores de texto, imagen o metadatos (ver [Filtrado Basado en Contenido](../fundamentals/content-based)).
- **Tráfico de Exploración Garantizado**: Asignar una pequeña cuota de tráfico (p. ej., 2%–5% de las impresiones) para probar ítems nuevos en cohortes segmentadas y recopilar señales tempranas de interacción.
- **Exploración vs. Explotación (Bandidos)**:
  - **Epsilon-Greedy**: Con probabilidad `ε`, insertar un ítem exploratorio en lugar de la mejor opción voraz.
  - **UCB (Upper Confidence Bound)**: Impulsar ítems con alta incertidumbre: `score(i) = mean_reward(i) + c · sqrt(ln(N) / n_i)`.
  - **Thompson Sampling**: Muestrear estimaciones de recompensa desde la distribución posterior de cada ítem (p. ej., distribución Beta para clics) y elegir la muestra más alta.

## Re-ranking: De Puntuaciones Individuales a Listas Óptimas

Los modelos de ranking fino puntúan cada candidato **de forma independiente** (`score(u, i)`). Ordenar simplemente por la puntuación bruta puede producir una mala experiencia de usuario —por ejemplo, mostrar cinco productos casi idénticos o cuatro videos seguidos del mismo creador.

La etapa de **Re-ranking** optimiza **toda la lista de salida** de forma conjunta.

### Relevancia Marginal Máxima (MMR)

MMR selecciona vorazmente el siguiente ítem equilibrando la relevancia frente a la redundancia con los ítems ya seleccionados `S`:

```text
next_item = argmax_{i ∈ R \ S} [ λ · rel(u, i) - (1 - λ) · max_{j ∈ S} sim(i, j) ]
```

- `λ = 1.0`: Ordenamiento puro por relevancia.
- `λ` menor: Mayor penalización de diversidad contra ítems redundantes.

### Procesos Puntuales Determinantales (DPP)

**DPP** modela matemáticamente tanto la calidad del ítem como la diversidad global del conjunto mediante el determinante de una matriz kernel `L`, donde las entradas de la diagonal capturan la relevancia del ítem y las entradas fuera de la diagonal capturan la similitud por pares. La inferencia MAP voraz para DPP se ejecuta lo suficientemente rápido para el re-ranking online Top-K (normalmente `K ≤ 50`).

### Restricciones Prácticas de Negocio y Producto

Además de la diversidad algorítmica, los re-rankers en producción aplican reglas deterministas:

- **Deduplicación y Filtrado de Ítems Vistos**: Eliminar ítems que el usuario ya vio, compró o descartó (a menudo utilizando filtros de Bloom o conjuntos en Redis).
- **Reglas de Dispersión / Dosificación (Scatter / Pacing)**: Limitar los ítems consecutivos del mismo autor, marca o categoría (p. ej., «como máximo 1 ítem por creador en cualquier ventana de 5 posiciones»).
- **Mezcla de Ranuras (Slot Blending)**: Combinar recomendaciones orgánicas con ítems patrocinados, selecciones editoriales o ítems nuevos en arranque en frío en posiciones controladas.

## Referencias

- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). *WWW 2010*.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *ACM SIGIR 1998*.
- Chen, L., Zhang, G., & Zhou, E. (2018). [Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity](https://arxiv.org/abs/1709.05135). *NeurIPS 2018*.
