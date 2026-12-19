---
sidebar_position: 1
---

# Métricas de Evaluación

¿Ayudaron las recomendaciones a Alice a encontrar lo que buscaba? Primero hay que decidir qué cuenta como un acierto. Si queremos que descubra productos nuevos, un clic en uno de ellos es una pista. Si queremos vender más, podemos contar las compras.

## Evalúa dos recomendaciones a mano

En una **evaluación offline** volvemos a un momento del pasado. Elige una fecha de corte y usa solo la información disponible hasta entonces para recomendar productos. Reserva los clics de la semana siguiente para comprobar el resultado.

1. En el [ejercicio de Alice](../first-recommendations), al sumar dos puntos por la coincidencia de categoría, recomendamos primero un **gel energético** y después unas **zapatillas Lite**.
2. La semana siguiente, Alice hace clic en el **gel energético**, un **reloj GPS** y un **chaleco de hidratación**. Para esta prueba, esos tres productos son *relevantes*.
3. Solo el gel figura en ambas listas. Tenemos **un acierto**.

**K** indica cuántas recomendaciones evaluamos empezando por la primera. Aquí K vale 2.

| Pregunta | Métrica | Resultado de Alice |
| --- | --- | --- |
| ¿Cuántas de las dos recomendaciones acertamos? | Precisión (Precision@2) | 1 de 2 = 50 % |
| ¿Cuántos de los tres productos que consultó después le recomendamos? | Exhaustividad (Recall@2) | 1 de 3 ≈ 33 % |

**¿Qué pasa si intercambiamos las zapatillas y el gel?** Las dos fracciones se mantienen. Pero si Alice solo mira el primer producto, se perderá el gel. Métricas como NDCG y MRR dan más puntos a los aciertos que aparecen antes.

Para comparar dos métodos, repite la prueba con muchas personas y mantén la misma fecha de corte, catálogo y valor de K. Como referencia, puedes usar la puntuación media que obtendrías al recomendar los productos más populares hasta la fecha de corte.

## Métricas Offline de Recuperación y Ranking Top-K

### Precision@K y Recall@K

Para el usuario `u`, `L_K` contiene los primeros K productos distintos recomendados y `G_u` los productos relevantes reservados para la prueba. `|L_K ∩ G_u|` cuenta los aciertos. En la etapa de recuperación, Recall@K indica qué fracción de los productos relevantes pasó a la lista de candidatos que se van a ordenar.

```text
Precision@K = |L_K ∩ G_u| / K
Recall@K    = |L_K ∩ G_u| / |G_u|
```

### NDCG@K (Normalized Discounted Cumulative Gain)

**NDCG@K** da más peso a los productos relevantes que aparecen primero. En la prueba de Alice, `rel_r` vale 1 si acertamos en la posición `r` y 0 en caso contrario. También podemos dar más puntos a una compra que a un clic.

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

`IDCG@K` es el mayor valor de DCG@K posible para esos productos relevantes. Si hay al menos uno, al dividir la puntuación de la lista ideal por ese valor se obtiene 1.

### MRR (Mean Reciprocal Rank)

**MRR** promedia los inversos de las posiciones del primer acierto entre los usuarios de `U`. Para Alice, el gel suma 1 si aparece primero o 1/2 si aparece segundo. Una lista sin aciertos suma 0.

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

Esta medida resulta útil cuando se busca encontrar rápidamente un buen resultado.

## Métricas Offline de CTR y Calibración

De cada 100 productos mostrados a los que el modelo asigna un 20 % de probabilidad de clic, ¿reciben un clic unos 20? Esa es la idea de la **calibración**. Un modelo puede ordenar bien los productos y aun así sobreestimar sus probabilidades.

- **AUC (ROC-AUC)** mide con qué frecuencia, al elegir al azar un producto que recibió un clic y otro que se mostró pero no recibió ninguno, el primero tiene mayor puntuación. Los empates cuentan como medio acierto.
- **GAUC (Group AUC)** calcula el AUC por usuario entre quienes tienen registros con y sin clic. Después calcula la media, a menudo ponderada por el número de productos mostrados. Así se comparan productos que vio la misma persona.
- La **pérdida logarítmica (LogLoss o entropía cruzada binaria)** penaliza especialmente los errores cometidos con mucha confianza. Cuanto menor sea, mejor. Para comprobar la calibración, agrupa predicciones similares y compara las tasas de clics previstas con las observadas.

## Métricas Más Allá de la Precisión

Una lista de cinco pares de zapatillas similares puede puntuar bien y dejar poco espacio para descubrir otros productos.

- La **cobertura del catálogo** mide la proporción de productos recomendados a al menos una persona.
- La **diversidad dentro de la lista (ILD)** mide la diferencia media entre los pares de productos de una misma lista.
- La **novedad y la exposición de la cola larga** indican con qué frecuencia se ven productos desconocidos o poco populares.

## Pruebas A/B en Línea

Alice solo puede hacer clic en productos que llega a ver. Si el sistema anterior apenas mostraba relojes, los registros podrían subestimar su interés por ellos. Ese es el **sesgo de exposición**.

En una **prueba A/B** se asigna al azar a cada usuario al sistema actual o al nuevo. Elige de antemano un objetivo, como el porcentaje de personas que compran algo en una semana. Compara los grupos y comprueba si la diferencia podría deberse al azar.

- A corto plazo, observa la proporción de impresiones que generan un clic (CTR), la tasa de conversión y el tiempo de permanencia.
- A largo plazo, comprueba si los usuarios vuelven, ocultan recomendaciones o cancelan su suscripción.
- Vigila las respuestas lentas, los errores y el coste de cómputo por cada mil solicitudes.

Prueba el [ejercicio en Python](../practical-tutorials/hands-on-mini-recsys) para ver cómo cambian Recall@4 y NDCG@4 al sustituir la cuarta recomendación.

## Referencias

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
