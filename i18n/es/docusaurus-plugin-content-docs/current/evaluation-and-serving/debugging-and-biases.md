---
sidebar_position: 5
---

# Sesgos, Trampas y Guía de Resolución de Problemas

Incluso los modelos matemáticamente sólidos suelen rendir por debajo de lo esperado en producción debido a **sesgos de retroalimentación** y errores sutiles de ingeniería. Esta página resume los principales sesgos en sistemas de recomendación y ofrece una guía práctica de resolución de problemas.

## Sesgos Comunes en Recomendación y Cómo Mitigarlos

### 1. Sesgo de Posición (Position Bias)

Los usuarios hacen clic en la posición #1 con mucha más frecuencia que en la posición #10 simplemente porque miran primero la parte superior de la pantalla, no necesariamente porque la posición #1 sea mejor.

- **Síntoma**: El modelo memoriza lo que el ranker anterior colocó arriba, estancando las mejoras.
- **Soluciones**:
  - **Característica de Posición + Puesta a Cero en Inferencia (PAL / Modelado Consciente de la Posición)**: Incluye `position` como característica (o en una torre lateral superficial) *durante el entrenamiento* para que la torre principal aprenda la relevancia real; en *tiempo de servicio*, fija `position = 0` (o descarta la torre de posición) para todos los candidatos.
  - **Ponderación por Propensión Inversa (IPS)**: Repondera las muestras de entrenamiento por `1 / P(examined | position)`, estimada a partir de pequeños experimentos aleatorizados de intercambio de posiciones.

### 2. Sesgo de Popularidad (El Rico se Hace Más Rico)

Los ítems populares reciben más impresiones → más clics → puntuaciones predichas aún más altas → los ítems de nicho y los nuevos se quedan sin exposición.

- **Síntoma**: Alto AUC offline, baja cobertura del catálogo, descubrimiento de cola larga estancado.
- **Soluciones**:
  - Aplicar **corrección logQ** en el entrenamiento softmax dentro del lote de Dos Torres (`logit_corrected = logit - log(p_item)`).
  - Penalizar ítems concentradores (*hubs*) en ItemCF (`1 / sqrt(|N(i)| · |N(j)|)` o similitud Swing).
  - Reservar tráfico dedicado de exploración o impulsar la frescura en el re-ranking.

### 3. Sesgo de Selección / Exposición

Solo observas clics en los ítems que el **sistema actual decidió mostrar**. Los ítems no mostrados son invisibles en tus registros de entrenamiento.

- **Síntoma**: La evaluación offline favorece a los modelos similares al modelo heredado en producción y subestima canales de recuperación genuinamente distintos.
- **Soluciones**:
  - Mezclar negativos aleatorios uniformes junto con negativos impresos al entrenar modelos de recuperación.
  - Recopilar una pequeña **porción de exploración aleatorizada** (p. ej., 0.5%–1% del tráfico) para crear benchmarks de evaluación offline sin sesgo.

### 4. Bucles de Retroalimentación y Cámaras de Eco

Un usuario hace clic en un tema sensacionalista o muy estrecho → el modelo inunda el feed con ese tema → el usuario sigue haciendo clic por falta de alternativas → la retención a largo plazo cae.

- **Soluciones**:
  - Supervisar la **retención a largo plazo**, la **Diversidad Intralista (ILD)** y la **retroalimentación negativa (ocultar/reportar/rebote rápido)** como métricas de resguardo en pruebas A/B.
  - Usar [re-ranking de diversidad MMR / DPP](./cold-start-and-reranking) y límites de dosificación por categoría o creador.

## Por Qué Mejoran las Métricas Offline Mientras Caen las Métricas Online

Uno de los momentos más frustrantes en la ingeniería de RecSys es ver cómo un `+0.5%` de GAUC offline se convierte en `-1.0%` de CTR online. Comprueba estas cinco causas en orden:

1. **Desajuste de Características Entrenamiento–Servicio**: Una característica tiene distribuciones, manejo de nulos o frescura ligeramente distintos online frente a offline. Compara los histogramas de características registradas en servicio contra los histogramas del entrenamiento offline.
2. **Desalineación del Objetivo Offline**: Optimizar puramente la predicción de clics (`pCTR`) suele impulsar el *clickbait*, perjudicando el tiempo de permanencia, las compras o la retención.
3. **Regresión de Latencia**: Un modelo más pesado añade `+40 ms` de latencia, haciendo que más usuarios abandonen antes de que el feed se renderice o disparando timeouts y respaldos.
4. **Deriva de Calibración**: El orden del ranking (AUC) mejoró, pero las probabilidades predichas se desplazaron (`mean(pCTR) = 0.08` cuando el CTR real es `0.04`), rompiendo la combinación multitarea posterior (`w1 · pCTR + w2 · pCVR`) o las fórmulas de eCPM en anuncios.
5. **Fuga en las Muestras**: La evaluación offline filtró accidentalmente estadísticas futuras o negativos no vistos (ver [Ingeniería de Características y Prevención de Fugas](./feature-engineering-and-data)).

## Matriz de Resolución de Problemas en Producción

| Síntoma | Causas Raíz Más Probables | Primeras Comprobaciones Concretas |
| --- | --- | --- |
| **El CTR online cayó de repente tras un despliegue** | Desajuste de esquema de características, desalineación de mapeo/vocabulario de IDs, serialización rota o disparo de respaldo por timeout | Revisar tasa de respaldo y latencia P99; inspeccionar panel de tasa de nulos en características; comparar distribución de puntuaciones del modelo frente a la versión anterior |
| **El modelo devuelve puntuaciones casi constantes para todos los ítems** | Error en normalización de características (todos NaN/ceros), ReLU muertas/explosión de gradiente o desajuste de hash de IDs | Registrar tensores de entrada brutos para 10 solicitudes de muestra; comprobar varianza de puntuaciones predichas y normas de embeddings |
| **Los ítems nuevos reciben cero impresiones** | Falta canal de recuperación basado en contenido/frescura, CTR del ítem sin suavizar (`0/0`) o índice ANN desactualizado | Verificar que el ítem aparezca en el canal de recall fresco; confirmar prior de suavizado bayesiano `α`; revisar retraso de actualización del índice ANN |
| **El feed muestra ítems repetitivos o duplicados** | Filtro de ítems vistos expirado/roto, falta de deduplicación entre canales de recall o re-ranker omitido | Inspeccionar TTL de `seen_items` en Redis; verificar deduplicación por ID antes del ranking; comprobar reglas de dispersión/diversidad en el re-ranker |
| **Picos en la latencia P99** | Gran expansión (*fan-out*) de candidatos, inferencia del modelo sin lotes, contención de claves calientes en Redis o pausas de GC | Desglosar tiempos de traza por etapa; acotar el número de candidatos por etapa; habilitar caché LRU en proceso para características de ítems calientes |
| **CTR alto pero caída en retención / GMV** | Amplificación de *clickbait*, optimización de un solo objetivo o penalizaciones débiles a la retroalimentación negativa | Auditar manualmente los ítems más impresos; añadir tareas de tiempo de permanencia / finalización / compra y penalizar rebotes rápidos (`< 3s`) |

## Disciplina Práctica de Despliegue Previo al Lanzamiento

Antes de liberar cualquier nuevo modelo de recuperación o ranking al 100% de los usuarios:

1. **Tráfico Sombra (Dark Launch)**: Duplica solicitudes en vivo hacia el nuevo modelo sin afectar a los usuarios; verifica la latencia P99, la tasa de errores, la tasa de características nulas y la distribución de puntuaciones.
2. **Inspección Manual de Cordura («Eyeball Test»)**: Revisa el Top-10 real de recomendaciones para 10–20 cuentas de prueba reales o perfiles tipo (usuario nuevo, usuario avanzado, interés de nicho). Los humanos detectan fallos evidentes (duplicados, idioma incorrecto, ítems obsoletos) más rápido que cualquier métrica.
3. **Interleaving o Despliegue Gradual A/B**: Incrementa el tráfico `1% -> 5% -> 20% -> 50% -> 100%`, vigilando las métricas de resguardo (latencia, tasa de ocultamiento, cobertura, calibración) en cada paso.

## Referencias

- Chen, J., Dong, H., Wang, X., Feng, F., Wang, M., & He, X. (2023). [Bias and Debias in Recommender System: A Survey and Future Directions](https://arxiv.org/abs/2010.03240). *ACM TOIS*, 41(3).
- Guo, H., et al. (2019). [PAL: A Position-Bias Aware Learning Framework for CTR Prediction in Live Recommender Systems](https://doi.org/10.1145/3298689.3347033). *ACM RecSys 2019*.
- Joachims, T., Swaminathan, A., & Schnabel, T. (2017). [Unbiased Learning-to-Rank with Biased Feedback](https://arxiv.org/abs/1608.04468). *ACM WSDM 2017*.
- Zinkevich, M. (2017). [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml). Google.
