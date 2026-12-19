---
sidebar_position: 2
---

# Filtrado Basado en Contenido

La tienda acaba de añadir unas zapatillas. Nadie ha hecho clic en ellas todavía. ¿Ya se las podemos recomendar a Alice? Sí. El **filtrado basado en contenido** compara lo que la tienda sabe de cada producto con los intereses que Alice ha mostrado. Un dato como la categoría del producto se llama **característica**.

## De la categoría a la puntuación

1. **Describe cada producto.** Un **vector** es una lista ordenada de números. Reserva tres posiciones para `[zapatillas, calcetines, nutrición]`. Un `1` señala la categoría del producto. Las zapatillas Pro se representan con `[1, 0, 0]` y los calcetines de trail con `[0, 1, 0]`.
2. **Crea el perfil de Alice.** Alice hizo clic en ambos productos. Calcula la media de cada posición para obtener `[0.5, 0.5, 0]`.
3. **Puntúa los candidatos.** Busca la categoría de cada producto en el perfil. Las zapatillas nuevas obtienen `0.5` y el gel energético `0`. Estas puntuaciones sirven para comparar productos. El cero solo indica que Alice aún no ha hecho clic en esa categoría.

El [filtrado colaborativo](./collaborative-filtering) detectó una relación entre las zapatillas y el gel que las categorías no reflejan. Al combinar los dos métodos, Alice puede descubrir tanto el gel como las zapatillas nuevas.

Aquí elegimos qué significa cada posición del vector. ¿Puede un modelo aprender esos patrones por sí mismo? Descúbrelo con la [factorización de matrices](./matrix-factorization).

## Otras formas de describir los productos (opcional)

- **Metadatos estructurados**: Codificaciones one-hot o multi-hot de género, marca, autor, rango de precio, idioma o ubicación.
- **Contenido textual**:
  - Clásico: **TF-IDF** o **BM25** sobre títulos, descripciones y etiquetas.
  - Moderno: Embeddings densos preentrenados provenientes de modelos de lenguaje (p. ej., sentence transformers).
- **Contenido multimodal**: Codificadores visuales (p. ej., CLIP/ViT) para fotografías de productos o miniaturas de videos, y codificadores de audio para música o pódcasts.

### Construcción del Perfil de Usuario

Para dar más importancia a los clics recientes, asigna un peso positivo `a_i` a cada producto `i` del historial `H(u)`. Multiplica cada vector `x_i` por su peso, suma los resultados y divide por el peso total para obtener el perfil `p_u`.

```text
a_i = w(u, i) · decay(t_now - t_i)
p_u = (Σ_{i ∈ H(u)} a_i · x_i) / (Σ_{i ∈ H(u)} a_i)
```

Aquí `w(u, i)` refleja la intensidad de la interacción (p. ej., compra > guardado > clic) y `decay(Δt) = exp(-λ · Δt)` reduce el peso de las interacciones más antiguas.

Si el historial está vacío, puedes partir de las categorías que elija el usuario o mostrar productos populares.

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

Un sistema **híbrido** puede combinar ambas fuentes de información en distintas etapas del proceso de recomendación.

- **Recuperación multicanal**: Ejecutar en paralelo la recuperación basada en contenido y la recuperación colaborativa, y fusionar después los candidatos antes del ranking.
- **Fusión de características**: Introducir embeddings de contenido junto con embeddings colaborativos de ID en un modelo de ranking profundo unificado (como Wide & Deep o DeepFM).
- **Respaldo / Conmutación (Fallback / Switching)**: Usar recomendaciones basadas en contenido para ítems fríos o usuarios con pocas interacciones, desplazando gradualmente el peso hacia las señales colaborativas a medida que crece el volumen de interacciones.

## Referencias

- Pazzani, M. J., & Billsus, D. (2007). [Content-Based Recommendation Systems](https://doi.org/10.1007/978-3-540-72079-9_10). In *The Adaptive Web*, Springer.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). [Content-based Recommender Systems: State of the Art and Trends](https://doi.org/10.1007/978-0-387-85820-3_3). In *Recommender Systems Handbook*, Springer.
