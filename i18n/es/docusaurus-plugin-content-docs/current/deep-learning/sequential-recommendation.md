---
sidebar_position: 3
---

# Recomendación Secuencial

Los intereses de los usuarios son **dinámicos y multifacéticos**: alguien que busca auriculares por la mañana puede comprar zapatillas para correr por la tarde. Los **modelos de recomendación secuencial** tratan el historial reciente de interacciones de un usuario como una secuencia ordenada `[i_1, i_2, ..., i_T]` en lugar de una bolsa desordenada de ítems.

## Atención al Objetivo: DIN (Deep Interest Network)

Una capa de pooling estándar promedia todos los embeddings de ítems históricos en un único vector de usuario de longitud fija. Esto difumina los intereses diversos: si un usuario vio recientemente portátiles, guitarras y granos de café, promediar los tres diluye la señal al puntuar un molinillo de café candidato.

**DIN** resuelve esto aplicando **activación local (atención al objetivo / target attention)** condicionada al ítem candidato `v_target`:

```text
u(v_target) = Σ_{j=1..T} a(e_j, v_target) · e_j
```

- Los ítems del historial del usuario relevantes para `v_target` reciben pesos de atención altos `a(e_j, v_target)`.
- Los ítems históricos irrelevantes reciben un peso cercano a cero.
- De forma notable, DIN **no** obliga a que los pesos de atención sumen 1 (sin normalización softmax), lo que preserva la intensidad del interés (un usuario que hizo clic en 10 artículos de café tiene una activación más fuerte que uno que hizo clic en 1).

**DIEN (Deep Interest Evolution Network)** amplía DIN añadiendo una capa secuencial GRU con una compuerta de actualización atencional (AUGRU) para modelar cómo evolucionan los intereses paso a paso a lo largo del tiempo.

## Autoatención: SASRec y BERT4Rec

Inspiradas en los Transformers de NLP, las arquitecturas de autoatención capturan dependencias de largo alcance a través de la secuencia de interacciones de un usuario:

- **SASRec (Self-Attentive Sequential Recommendation)**: Utiliza bloques Transformer causales (de izquierda a derecha) para predecir el siguiente ítem `i_{t+1}` a partir de `[i_1, ..., i_t]`. Es rápido de entrenar y eficaz tanto para recuperación como para extracción de características secuenciales.
- **BERT4Rec**: Utiliza autoatención bidireccional con predicción de ítems enmascarados (objetivo cloze), permitiendo aprovechar el contexto anterior y posterior a una posición enmascarada durante el entrenamiento.

## Modelado de Secuencias Largas (SIM / TWIN)

En feeds de alta frecuencia (video corto, comercio electrónico), los usuarios acumulan miles de interacciones históricas, mucho más allá de lo que la atención completa puede procesar dentro de los límites de latencia online. Los **Modelos de Interés Basados en Búsqueda (SIM)** aplican un enfoque en dos pasos:

1. **Unidad de Búsqueda General (GSU)**: Filtra rápidamente el historial largo de un usuario (p. ej., los últimos 10,000 eventos) hasta quedarse con los ~50–100 ítems principales relacionados con el ítem candidato (por coincidencia de categoría o similitud de embeddings).
2. **Unidad de Búsqueda Exacta (ESU)**: Ejecuta atención al objetivo completa (como DIN) únicamente sobre esos ítems históricos filtrados.

## Consejos Prácticos para Modelos Secuenciales

- **Codificaciones de Posición y Diferencia Temporal**: Incluye tanto la posición relativa como el tiempo transcurrido (`log(t_now - t_j)`) para que el modelo distinga una acción de hace 2 minutos de otra de hace 2 semanas.
- **Embeddings de Tipo de Comportamiento**: Distingue clics, compras, omisiones y retroalimentación negativa dentro de la misma secuencia.
- **Prevención de Fuga de Características**: Construye siempre las secuencias de entrenamiento estrictamente a partir de interacciones ocurridas **antes** de la marca de tiempo del evento objetivo.

## Referencias

- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
- Zhou, G., Mou, N., Fan, Y., et al. (2019). [Deep Interest Evolution Network for Click-Through Rate Prediction (DIEN)](https://arxiv.org/abs/1809.03672). *AAAI 2019*.
- Kang, W.-C., & McAuley, J. (2018). [Self-Attentive Sequential Recommendation (SASRec)](https://arxiv.org/abs/1808.09781). *IEEE ICDM 2018*.
- Sun, F., Liu, J., Wu, J., et al. (2019). [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690). *CIKM 2019*.
- Pi, Q., Zhou, G., Zhang, Y., et al. (2020). [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction (SIM)](https://arxiv.org/abs/2006.05639). *CIKM 2020*.
