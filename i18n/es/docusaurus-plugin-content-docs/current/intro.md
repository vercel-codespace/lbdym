---
sidebar_position: 1
slug: /intro
---

# Visión General de los Algoritmos de Recomendación

Los sistemas de recomendación predicen qué ítems (productos, artículos, videos, canciones o conexiones) son más relevantes para un usuario específico en un contexto dado. En lugar de depender de un único modelo monolítico, los sistemas de recomendación modernos en producción utilizan una **arquitectura de embudo multietapa** para equilibrar relevancia, latencia y diversidad entre millones de ítems candidatos.

## El Pipeline Multietapa

Al atender una solicitud de usuario bajo presupuestos de latencia estrictos (normalmente entre 50 y 200 ms de extremo a extremo), puntuar cada ítem de un catálogo de millones con una red neuronal pesada resulta inviable. En su lugar, los sistemas reducen progresivamente el conjunto de candidatos:

```text
Catálogo Completo de Ítems (10^6 - 10^8 ítems)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. Recuperación / Recall (10^2 - 10^3)  │  Generación rápida de candidatos (CF, Dos Torres + ANN, Reglas)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. Ranking Grueso (opcional, ~10^2)     │  Modelo ligero para podar candidatos rápidamente
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. Ranking Fino (~10 - 50)              │  Modelos ricos con cruce de características / secuencias (DeepFM, DCN, DIN)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. Re-ranking (Top-K mostrado al usuario)│  Diversidad (MMR/DPP), reglas de negocio, deduplicación, dosificación
└─────────────────────────────────────────┘
```

### Responsabilidades de Cada Etapa

| Etapa | Objetivo | Tamaño Típico de Candidatos | Algoritmos Comunes |
| --- | --- | --- | --- |
| **Recuperación (Recall)** | Maximizar la cobertura de ítems relevantes con muy baja latencia | Millones → Cientos | ItemCF, Swing, Factorización de Matrices, Dos Torres + ANN |
| **Ranking Grueso (Coarse Ranking)** | Filtrar a bajo costo los resultados de recuperación multicanal | Miles → Cientos | Regresión Logística, MLP ligero, modelos destilados |
| **Ranking Fino (Fine Ranking)** | Predecir con precisión objetivos de interacción (CTR, CVR, tiempo de visualización) | Cientos → Decenas | FM, Wide & Deep, DeepFM, DCN, DIN, Multi-Task (MMoE) |
| **Re-ranking** | Optimizar la experiencia a nivel de lista en lugar de puntuaciones individuales | Decenas → Top-K final | MMR, DPP, Transformers por lista (Listwise), restricciones de negocio |

## Retroalimentación Explícita vs. Implícita

Los modelos de recomendación aprenden de dos clases principales de señales de usuario:

- **Retroalimentación explícita**: Expresiones directas de preferencia del usuario, como calificaciones de 1 a 5 estrellas, me gusta/no me gusta o reseñas. Ofrece una señal de alta claridad, pero es muy dispersa porque la mayoría de los usuarios rara vez califican ítems.
- **Retroalimentación implícita**: Registros de comportamiento como clics, vistas, tiempo de permanencia, añadir al carrito, compras u omisiones. Es abundante y refleja el comportamiento real, pero contiene ruido (la ausencia de un clic no siempre significa desagrado; un clic puede ser accidental).

Los sistemas modernos a gran escala dependen principalmente de la **retroalimentación implícita**, combinando con frecuencia múltiples objetivos (clic, finalización, me gusta, compra) mediante aprendizaje multitarea.

## Hoja de Ruta de la Documentación

- **Intuición End-to-End**: [Cómo Funciona una Solicitud de Recomendación](./request-walkthrough) — sigue una solicitud real de usuario a través de todas las etapas con números concretos.
- **Fundamentos**: [Filtrado Colaborativo](./fundamentals/collaborative-filtering), [Filtrado Basado en Contenido](./fundamentals/content-based) y [Factorización de Matrices](./fundamentals/matrix-factorization).
- **Modelos de Deep Learning**: [Recuperación de Dos Torres](./deep-learning/two-tower-retrieval), [Ranking CTR y Cruce de Características](./deep-learning/ctr-ranking) y [Recomendación Secuencial](./deep-learning/sequential-recommendation).
- **Evaluación y Producción**: [Métricas de Evaluación](./evaluation-and-serving/evaluation-metrics), [Arranque en Frío y Re-ranking](./evaluation-and-serving/cold-start-and-reranking), [Ingeniería de Características y Muestreo](./evaluation-and-serving/feature-engineering-and-data), [Servicio Online y Búsqueda ANN](./evaluation-and-serving/serving-architecture-and-ann) y [Guía de Sesgos y Resolución de Problemas](./evaluation-and-serving/debugging-and-biases).
- **Tutoriales Prácticos**: [Implementación End-to-End](./practical-tutorials/end-to-end-implementation), [Recomendación en E-Commerce](./practical-tutorials/ecommerce-recommendation), [Feed de Video Corto](./practical-tutorials/short-video-feed), [Feeds de Noticias y Redes Sociales](./practical-tutorials/news-and-social-feed) y [Laboratorio Práctico: Mini Recomendador Multietapa](./practical-tutorials/hands-on-mini-recsys).
- **Glosario**: [Glosario de Términos](./glossary).
- **Referencias**: [Lecturas Adicionales e Índice de Artículos](./references).

## Referencias

- Ricci, F., Rokach, L., & Shapira, B. (Eds.). *Recommender Systems Handbook*. Springer.
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
