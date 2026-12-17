---
sidebar_position: 3
---

# Ingeniería de Características, Muestreo y Prevención de Fugas

En sistemas de recomendación en producción, **mejores características y datos de entrenamiento más limpios superan habitualmente a arquitecturas de modelos más complejas**. Un LightGBM o DeepFM bien diseñado sobre características limpias y temporalmente exactas casi siempre vencerá a una red neuronal sofisticada entrenada con datos con fugas o mal muestreados.

## Taxonomía de Características para Modelos de Ranking

Los modelos de ranking en producción combinan cinco familias principales de características:

| Familia de Características | Ejemplos Concretos | Almacenamiento / Actualización |
| --- | --- | --- |
| **Perfil de Usuario** | `user_id`, país, idioma, antigüedad de la cuenta, nivel de actividad, afinidad histórica por categoría | Offline diario + caché online |
| **Atributos del Ítem** | `item_id`, categoría, marca/creador, rango de precio, antigüedad de publicación, embedding de contenido | Offline / nearline al actualizar el ítem |
| **Contexto** | Hora del día, día de la semana, SO del dispositivo, tipo de red, ubicación/escena (`home_feed`, `detail_page`) | Calculado en tiempo de solicitud |
| **Estadísticas / Agregadas** | CTR del ítem a 7 días, impresiones del ítem en 24 horas, tasa promedio de finalización del creador, conteo de clics del usuario en 30 días | Lotes con ventana deslizante + streaming |
| **Cruce Usuario–Ítem y Secuencia** | ¿Hizo clic el usuario en esta categoría en los últimos 7 días? Relación entre precio promedio del usuario y precio del ítem; últimos `N` IDs de ítems clicados | Unión en tiempo real al servir |

### Consejos Prácticos de Preprocesamiento de Características

- **Discretización (Bucketing) de Características Continuas**: Los números brutos como `price = 49.99` o `item_age_hours = 312` tienen distribuciones de cola pesada. Aplica normalización `log1p(x)` y discretización por cuantiles (p. ej., 20 intervalos de igual frecuencia) para que las redes neuronales aprendan representaciones suaves.
- **CTR / Tasas Suavizadas**: Un ítem recién publicado con `1 clic / 1 impresión = 100% CTR` engañará al modelo. Usa suavizado bayesiano (de Laplace):
  ```text
  smoothed_CTR = (clicks + α · global_CTR) / (impressions + α)
  ```
  donde `α` es la fuerza del prior (p. ej., `α = 20`).
- **Manejo de Valores Faltantes e IDs Poco Frecuentes**: Mapea los IDs no vistos o de baja frecuencia (p. ej., los que aparecen menos de 5 veces en entrenamiento) a un contenedor dedicado `<UNK>` o a buckets de hash para que el modelo generalice limpiamente hacia ítems fríos.

## Construcción de Muestras de Entrenamiento y Muestreo Negativo

### 1. Muestras de Ranking (A Partir de Registros de Impresiones)

Para el ranking fino (CTR/CVR), las etiquetas de entrenamiento provienen directamente de **ítems impresos**:
- **Positivo (`y = 1`)**: Mostrado al usuario y clicado (o comprado / visto por encima del umbral).
- **Negativo (`y = 0`)**: Mostrado al usuario y *no* clicado.

> **Importante**: Cuenta un ítem como impresión negativa solo si el usuario realmente se desplazó por él o lo vio (impresión visible). Tratar ítems no vistos en la posición #50 como negativos introduce un ruido masivo en las etiquetas.

### 2. Muestras de Recuperación (Elección Cuidadosa de Negativos)

Los modelos de recuperación deben distinguir ítems relevantes entre todo el catálogo de millones, no solo entre ítems impresos anteriormente.

| Estrategia | Cómo Funciona | Ventajas y Desventajas |
| --- | --- | --- |
| **Negativos Aleatorios Uniformes** | Muestrea ítems al azar del catálogo | Fácil de implementar, pero demasiado «fáciles» (zapatillas vs. pañales) |
| **Negativos Dentro del Lote (In-Batch)** | Positivos de otros usuarios dentro del mismo mini-batch | Muy rápido, pero sobremuestrea ítems populares; requiere **corrección de popularidad logQ** |
| **Negativos Difíciles (Hard Negatives)** | Ítems impresos pero no clicados, o ítems ANN con alta puntuación de una época anterior | Afila las fronteras de decisión; mezcla ~10%–20% de negativos difíciles con negativos fáciles para evitar falsos negativos |

### 3. Retroalimentación Retrasada (Conversiones)

Los clics ocurren en segundos, pero las compras o suscripciones pueden suceder horas o días después. Si entrenas de inmediato con los registros de hoy, los ítems que *convertirán* mañana quedan mal etiquetados como `y = 0`. Mitigaciones prácticas:
- Esperar una ventana de atribución fija (p. ej., 24 h) para el entrenamiento offline de CVR, **o**
- Usar ponderación por importancia / función de pérdida para retroalimentación retrasada (p. ej., ES-DFM) en actualizaciones de CVR en streaming.

## Prevención de Fuga de Datos y Desajuste Entrenamiento–Servicio

La fuga de datos hace que el AUC offline parezca artificialmente alto (p. ej., `0.95`) mientras el rendimiento online colapsa. Vigila estas cuatro trampas clásicas:

### Trampa 1: División Aleatoria de Entrenamiento/Prueba

Dividir las interacciones de forma aleatoria permite que el modelo espíe los clics futuros de un usuario para predecir sus clics pasados.

- **Solución**: Utiliza siempre una **división basada en el tiempo**; por ejemplo, entrena con los días `1..21`, valida con el día `22` y prueba con el día `23`.

### Trampa 2: Fuga de Características Futuras (Uniones Sin Exactitud Temporal)

Si unes los registros de clics del martes con el *CTR semanal total* de un ítem calculado de lunes a domingo, ¡la característica ya contiene la etiqueta del martes!

- **Solución**: Impón **uniones temporales exactas (*point-in-time / as-of joins*)**. Toda característica para un evento en la marca temporal `t` debe agregar únicamente datos estrictamente anteriores a `t`.

```python
# Unión conceptual de características en punto en el tiempo (estrictamente antes de event_time)
def get_item_ctr_before(item_events, item_id, event_time, window_sec=86400):
    clicks = 0
    impressions = 0
    for ev in item_events[item_id]:
        if event_time - window_sec <= ev["ts"] < event_time:
            impressions += 1
            clicks += ev["clicked"]
    return (clicks + 20 * 0.05) / (impressions + 20)
```

### Trampa 3: Desajuste de Características Entrenamiento–Servicio (Train–Serve Skew)

El SQL offline calcula `7d_clicks` de forma diferente al trabajo online de Flink/Redis (distinta zona horaria, valor por defecto faltante o sobrescritura por lotes desactualizada).

- **Solución**: **Registra las características en tiempo de servicio** (toma una instantánea del vector exacto de características usado durante la inferencia online) y entrena directamente sobre esas instantáneas registradas siempre que el almacenamiento lo permita.

### Trampa 4: Fuga del Objetivo mediante Características Post-Clic

Incluir accidentalmente características que solo existen *después* de un clic (como `dwell_time`, `checkout_step` o `order_status`) dentro de un modelo de CTR.

- **Solución**: Mantén una revisión estricta de esquemas que separe las **características previas a la solicitud** (permitidas como entradas del modelo) de las **etiquetas posteriores a la impresión** (permitidas solo como objetivos o agregados de eventos futuros).

## Lista de Verificación Antes de Entrenar un Nuevo Modelo

- [ ] Los conjuntos de entrenamiento/validación/prueba están divididos estrictamente por marca temporal.
- [ ] Todas las estadísticas agregadas (CTR, conteos, promedios) usan únicamente eventos anteriores a la marca temporal de la impresión.
- [ ] Los ítems no vistos quedan excluidos de las muestras negativas de ranking.
- [ ] El cálculo de características coincide entre el entrenamiento offline y el servicio online (o utiliza instantáneas de características registradas).
- [ ] Los IDs fríos/no vistos y las características numéricas faltantes tienen valores de respaldo explícitos y probados.

## Referencias

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Yang, J., et al. (2020). [Mixed Negative Sampling for Learning Two-Tower Neural Networks in Recommendations](https://doi.org/10.1145/3366424.3386195). *WWW 2020*.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). *ACM KDD 2014*.
