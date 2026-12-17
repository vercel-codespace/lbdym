---
sidebar_position: 2
---

# Filtrado Basado en Contenido

El **Filtrado Basado en Contenido (Content-Based Filtering)** recomienda ítems cuyos atributos coinciden con las preferencias históricas de un usuario. A diferencia del filtrado colaborativo, se apoya en las **características de los ítems** (texto, etiquetas, categorías, imágenes, audio, metadatos estructurados) en lugar de en la coincidencia entre usuarios.

## Cómo Funciona

Un pipeline basado en contenido consta de tres etapas:

1. **Representación del Ítem**: Convertir cada ítem en un vector numérico de características `x_i`.
2. **Construcción del Perfil de Usuario**: Agregar los vectores de los ítems con los que el usuario interactuó positivamente en un vector de perfil de usuario `p_u`.
3. **Emparejamiento y Puntuación**: Ordenar los ítems candidatos no vistos según su similitud con `p_u` (p. ej., similitud coseno o un clasificador entrenado).

### Extracción de Características del Ítem

- **Metadatos estructurados**: Codificaciones one-hot o multi-hot de género, marca, autor, rango de precio, idioma o ubicación.
- **Contenido textual**:
  - Clásico: **TF-IDF** o **BM25** sobre títulos, descripciones y etiquetas.
  - Moderno: Embeddings densos preentrenados provenientes de modelos de lenguaje (p. ej., sentence transformers).
- **Contenido multimodal**: Codificadores visuales (p. ej., CLIP/ViT) para fotografías de productos o miniaturas de videos, y codificadores de audio para música o pódcasts.

### Construcción del Perfil de Usuario

Un perfil de usuario sencillo pero eficaz consiste en un promedio ponderado de los vectores de los ítems con los que ha interactuado, incorporando decaimiento temporal para que los intereses recientes tengan mayor peso:

```text
p_u = Σ_{i ∈ H(u)} w(u, i) · decay(t_now - t_i) · x_i
```

donde `w(u, i)` refleja la intensidad de la interacción (p. ej., compra > guardado > clic) y `decay(Δt) = exp(-λ · Δt)` reduce el peso de las interacciones más antiguas.

Como alternativa, se puede entrenar un modelo supervisado por usuario (o compartido) que prediga si el usuario `u` interactuará con un ítem dado `(user_features, item_features)`.

## Compromisos frente al Filtrado Colaborativo

| Dimensión | Basado en Contenido | Filtrado Colaborativo |
| --- | --- | --- |
| **Arranque en Frío de Nuevos Ítems** | Lo resuelve bien de inmediato usando metadatos del ítem | Tiene dificultades hasta acumular interacciones |
| **Arranque en Frío de Nuevos Usuarios** | Requiere preferencias iniciales o etiquetas de bienvenida | Tiene dificultades hasta acumular interacciones |
| **Conocimiento del Dominio** | Requiere metadatos de calidad / ingeniería de características | Independiente del dominio (usa solo IDs de interacción) |
| **Serendipia** | Menor: tiende a mantenerse dentro de temas conocidos | Mayor: descubre patrones entre temas a través de pares |
| **Explicabilidad** | Alta («Coincide con etiquetas: Python, Sistemas Distribuidos») | Media («A usuarios con gustos similares les gustó esto») |

## Sistemas de Recomendación Híbridos

En la práctica, el filtrado basado en contenido puro crea una «burbuja de filtro», mientras que el filtrado colaborativo puro falla con ítems recientes. Los sistemas en producción casi siempre implementan **enfoques híbridos**:

- **Recuperación multicanal**: Ejecutar en paralelo la recuperación basada en contenido y la recuperación colaborativa, y fusionar después los candidatos antes del ranking.
- **Fusión de características**: Introducir embeddings de contenido junto con embeddings colaborativos de ID en un modelo de ranking profundo unificado (como Wide & Deep o DeepFM).
- **Respaldo / Conmutación (Fallback / Switching)**: Usar recomendaciones basadas en contenido para ítems fríos o usuarios con pocas interacciones, desplazando gradualmente el peso hacia las señales colaborativas a medida que crece el volumen de interacciones.

## Referencias

- Pazzani, M. J., & Billsus, D. (2007). [Content-Based Recommendation Systems](https://doi.org/10.1007/978-3-540-72079-9_10). In *The Adaptive Web*, Springer.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). [Content-based Recommender Systems: State of the Art and Trends](https://doi.org/10.1007/978-0-387-85820-3_3). In *Recommender Systems Handbook*, Springer.
