---
sidebar_position: 1.5
---

# Cómo Funciona una Solicitud de Recomendación (Paso a Paso)

Para hacer concreto el [pipeline multietapa](./intro), tracemos **una sola solicitud** desde el momento en que un usuario abre una aplicación hasta que los ítems ordenados aparecen en pantalla —y, finalmente, regresan al conjunto de datos de entrenamiento.

## El Escenario

- **Usuario**: Alice (`u_42`), una usuaria existente que recientemente hizo clic en zapatillas para correr, calcetines de trail running y un artículo sobre nutrición para maratón.
- **Contexto**: Feed de inicio de la app móvil, viernes a las `20:05`, iOS, Wi-Fi.
- **Catálogo**: `2,000,000` de ítems activos.
- **Presupuesto de Latencia**: `100 ms` de extremo a extremo.

## Línea de Tiempo de la Solicitud End-to-End

```text
t =   0 ms │ El cliente envía GET /recommend?user_id=u_42&scene=home_feed
           ▼
t =   8 ms │ 1. Obtención de Características (Redis / Feature Store Online)
           │    - Perfil de usuario: age_bucket=25-34, city=Seattle
           │    - Clics en tiempo real (últimos 20): [shoe_101, sock_88, gel_19, ...]
           │    - Filtro de Bloom de vistos/comprados: 450 ítems vistos recientemente
           ▼
t =  28 ms │ 2. Recuperación Multicanal (en paralelo, 2M -> 600 candidatos)
           │    - Canal A (ItemCF):         200 ítems similares a los clics recientes
           │    - Canal B (Dos Torres ANN): 250 ítems vía búsqueda vectorial HNSW
           │    - Canal C (Tendencia/Nuevos): 150 ítems populares + arranque en frío
           │    - Fusionar, deduplicar, eliminar vistos/sin stock -> 420 candidatos
           ▼
t =  40 ms │ 3. Ranking Grueso (modelo ligero opcional, 420 -> 100)
           │    - Producto interno rápido / MLP pequeño poda candidatos débiles
           ▼
t =  72 ms │ 4. Ranking Fino (DeepFM / DIN + Multitarea, 100 -> 100 puntuados)
           │    - Obtener características del ítem + cruzar con historial del usuario
           │    - Predecir pCTR, pCVR y tiempo de permanencia esperado para cada ítem
           ▼
t =  86 ms │ 5. Re-ranking y Reglas de Negocio (100 -> Top-5 mostrado)
           │    - Combinar puntuaciones multitarea -> diversidad MMR -> límite por creador/marca
           │    - Inyectar 1 ítem nuevo de exploración en la posición #4
           ▼
t =  95 ms │ 6. Respuesta devuelta al cliente + Registro asíncrono de impresiones a Kafka
```

## Ejemplo Práctico Concreto (Dentro de Ranking y Re-ranking)

Supongamos que, tras la recuperación y el ranking grueso, el modelo de ranking fino puntúa los mejores candidatos con una puntuación de utilidad combinada:

```text
Score = 1.0 · pCTR + 4.0 · pCVR
```

| ID de Ítem | Título | Categoría | Marca | pCTR | pCVR | Puntuación Bruta |
| --- | --- | --- | --- | --- | --- | --- |
| `i_10` | Carbon Trail Runner Pro | Zapatillas Running | Marca A | 0.14 | 0.030 | **0.260** |
| `i_11` | Carbon Trail Runner Lite | Zapatillas Running | Marca A | 0.13 | 0.028 | **0.242** |
| `i_12` | Road Marathon Shoe X | Zapatillas Running | Marca A | 0.12 | 0.025 | **0.220** |
| `i_25` | Merino Trail Socks (Pack de 3) | Accesorios | Marca B | 0.11 | 0.024 | **0.206** |
| `i_40` | GPS Running Watch S3 | Wearables | Marca C | 0.09 | 0.022 | **0.178** |
| `i_99` | Nuevo Pack de Geles con Electrolitos *(nuevo)* | Nutrición | Marca D | 0.05 | 0.010 | **0.090** |

### ¿Qué ocurre SIN Re-ranking?

Ordenar estrictamente por `Puntuación Bruta` produce:
`[i_10, i_11, i_12, i_25, i_40]`

- Las posiciones 1 a 3 son **tres zapatillas para correr casi idénticas de la misma marca (Marca A)**.
- Si Alice no está lista para comprar zapatillas en este momento, toda la primera pantalla se siente repetitiva y desaprovechada.
- El ítem nuevo `i_99` nunca recibe exposición, por lo que permanece estancado en arranque en frío.

### ¿Qué ocurre CON Re-ranking?

Al aplicar tres reglas simples de re-ranking:
1. **Dispersión de marca**: como máximo 1 ítem por marca en las 3 primeras posiciones.
2. **Diversidad MMR**: penalizar ítems de la misma categoría que los ítems ya seleccionados.
3. **Exploración de arranque en frío**: reservar la posición #4 para un ítem nuevo relevante (`i_99`).

El Top-5 final servido se convierte en:

| Posición | ID de Ítem | Por Qué Quedó Aquí |
| --- | --- | --- |
| **1** | `i_10` (Carbon Trail Runner Pro) | Puntuación combinada más alta (`0.260`) |
| **2** | `i_25` (Merino Trail Socks) | Alta puntuación (`0.206`) + categoría y marca distintas (`i_11`, `i_12` se posponen) |
| **3** | `i_40` (GPS Running Watch S3) | Categoría complementaria + sólido valor de conversión |
| **4** | `i_99` (Nuevo Pack de Geles con Electrolitos) | Exploración dirigida de arranque en frío alineada con el clic de nutrición de Alice |
| **5** | `i_11` (Carbon Trail Runner Lite) | Sólida segunda opción de zapatillas ubicada tras la ventana de diversidad |

## Cerrando el Bucle de Retroalimentación

La solicitud **no** termina cuando la pantalla se renderiza:

1. **Registro de Impresiones**: El servidor registra `(request_id, user_id=u_42, shown_items=[i_10, i_25, i_40, i_99, i_11], positions=[1..5], model_version="ranker_v14", features_snapshot)`.
2. **Registro de Acciones**: Alice pasa de largo `i_10`, hace clic en `i_25` (calcetines) y los compra 2 minutos después.
3. **Actualización de Características en Tiempo Real (Segundos)**: Un proceso en streaming (p. ej., Kafka + Flink) añade `i_25` a la lista de clics recientes de Alice en Redis y agrega `i_25` a su filtro de compras; así, en su próxima actualización, deja de ver de inmediato los mismos calcetines y comienza a ver accesorios relacionados.
4. **Unión de Datos de Entrenamiento (Horas/Diaria)**: Un pipeline offline une los registros de impresiones con los registros de clics/compras mediante `request_id` para construir filas etiquetadas de entrenamiento (`i_25` = clic + compra positivos; `i_10`, `i_40` = impresiones negativas) para el reentrenamiento del modelo de mañana.

## Puntos Clave

- **Ningún modelo único lo hace todo**: La recuperación optimiza la *velocidad y cobertura*, el ranking fino optimiza *probabilidades calibradas* y el re-ranking optimiza la *experiencia de usuario y restricciones de negocio*.
- **El estado fluye en un bucle**: Los registros de servicio de hoy se convierten en las etiquetas de entrenamiento de mañana, razón por la cual un registro limpio y una [ingeniería de características libre de fugas](./evaluation-and-serving/feature-engineering-and-data) importan tanto como la arquitectura del modelo.
- **Próximos pasos**: Profundiza en [Ingeniería de Características y Muestreo](./evaluation-and-serving/feature-engineering-and-data), [Servicio Online y Búsqueda ANN](./evaluation-and-serving/serving-architecture-and-ann), o ejecuta una versión mínima completa de este pipeline en [Laboratorio Práctico: Mini Recomendador Multietapa](./practical-tutorials/hands-on-mini-recsys).
