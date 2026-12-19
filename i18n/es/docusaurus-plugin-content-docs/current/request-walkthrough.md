---
sidebar_position: 1.5
---

# Cómo funciona una solicitud de recomendación

Alice abre una aplicación de compras. Un paquete de calcetines ocupa el **cuarto** puesto por puntuación, pero aparece en el **segundo** lugar de la pantalla. ¿Por qué?

Imagina una tienda mucho más grande que la del [primer ejercicio](./first-recommendations). En esta tienda, Alice solo ha mirado unas zapatillas de pista, unos calcetines de trail y un artículo sobre nutrición para maratones. La aplicación pide a la tienda que elija, entre dos millones de productos, cinco que Alice todavía no haya visto. Eso es una **solicitud de recomendación**.

## ¿Cómo se pasa de dos millones de productos a cinco?

La tienda quiere responder en una décima de segundo (100 milisegundos). Primero reúne una selección de productos prometedores, llamados **candidatos**, y reserva los cálculos más costosos para unos pocos. Estos tiempos de ejemplo se cuentan desde que la aplicación envió la solicitud.

| Tiempo transcurrido | Paso | Qué hace el sistema |
| --- | --- | --- |
| 8 ms | Buscar pistas | Consulta los clics y las compras recientes de Alice. |
| 28 ms | Recuperar candidatos | Reúne 600 sugerencias. Al eliminar los duplicados y los productos ya vistos o agotados, quedan 420 candidatos. |
| 40 ms | Hacer una primera selección | Una estimación rápida reduce la lista a 100. Una tienda pequeña podría omitir este paso. |
| 72 ms | Clasificar en detalle | Estima las probabilidades de clic y de compra para cada uno de los 100 productos y los ordena por puntuación. |
| 86 ms | Reordenar | Elige cinco productos que se complementen. |
| 95 ms | Responder | Envía la lista ordenada a la aplicación. |

<details>
<summary>¿De dónde salieron las 600 sugerencias?</summary>

El sistema hace tres búsquedas a la vez.

- El [filtrado colaborativo basado en productos](./fundamentals/collaborative-filtering) encuentra 200 productos en los que suelen hacer clic quienes también hicieron clic en los mismos artículos que Alice.
- Un [modelo de dos torres](./deep-learning/two-tower-retrieval) representa los intereses de Alice y cada producto mediante listas de números. Una búsqueda rápida encuentra 250 productos afines.
- La tienda aporta 150 productos populares o nuevos, entre ellos un gel energético recién lanzado que aún tiene pocos clics.

Si los calcetines no llegan a la lista de 420 candidatos, ni el mejor modelo de clasificación podrá colocarlos en segundo lugar. Solo puede puntuar los productos que le llegan.

</details>

## ¿Por qué los calcetines quedan cuartos por puntuación?

Supongamos que la tienda asigna un punto por clic y cuatro puntos más si ese clic conduce a una compra. Así da más peso a las compras. Un **modelo** utiliza patrones de visitas anteriores para estimar la probabilidad de cada resultado.

Estos son los seis productos con mayor puntuación. Ambos porcentajes indican lo que podría ocurrir cada vez que el producto aparece en pantalla.

| Producto | Marca | Clic | Clic y compra | Puntos |
| --- | --- | --- | --- | --- |
| Zapatillas Pro | A | 14 % | 3 % | 0,260 |
| Zapatillas Lite | A | 13 % | 2,8 % | 0,242 |
| Zapatillas de asfalto | A | 12 % | 2,5 % | 0,220 |
| Calcetines de lana merina | B | 11 % | 2,4 % | **0,206** |
| Reloj GPS | C | 9 % | 2,2 % | 0,178 |
| Gel energético nuevo | D | 5 % | 1 % | 0,090 |

Para los calcetines se esperan **0,11 + 4 × 0,024 = 0,206** puntos de media por aparición en pantalla. La puntuación sirve para ordenar los productos. La probabilidad estimada de compra sigue siendo del 2,4 %.

<details>
<summary>¿Qué relación tienen estos porcentajes con el CTR y la CVR?</summary>

Imagina que los calcetines aparecen en pantalla 1.000 veces en circunstancias similares. El modelo prevé unos 110 clics, de los que 24 acabarán en compra.

- La tasa de clics prevista (`pCTR`) es de 110 entre 1.000, un 11 %.
- La tasa de conversión prevista **entre los clics** (`pCVR`) es de 24 entre 110, aproximadamente un 21,8 %.
- La probabilidad prevista de clic y compra **por aparición en pantalla** (`pCTCVR`) es de 24 entre 1.000, un 2,4 %.

Por tanto, `pCTCVR = pCTR × pCVR`. La tienda usa la fórmula `puntuación = pCTR + 4 × pCTCVR`.

</details>

## ¿Por qué aparecen los calcetines en segundo lugar?

Si usáramos las cinco mejores puntuaciones, los tres primeros puestos serían para zapatillas de la marca A. Al **reordenar** la lista, la tienda tiene en cuenta qué otros productos ya ha elegido.

1. Para las tres primeras posiciones, elige por orden de puntuación y salta las marcas que ya han salido. Quedan **zapatillas Pro → calcetines → reloj GPS**.
2. Reserva la cuarta posición para el producto nuevo con mayor puntuación que encaje con los intereses de Alice. El **gel energético** tiene relación con el artículo que leyó. Dar una oportunidad a un producto del que se sabe poco se llama **exploración**.
3. Coloca en la última posición el producto restante con más puntos, las **zapatillas Lite**. El límite por marca solo se aplicaba a las tres primeras posiciones.

Los calcetines subieron porque las zapatillas Lite y las de asfalto eran de la misma marca que las Pro. Su puntuación siguió siendo de 0,206.

## ¿Qué puede aprender la aplicación de Alice?

Solo los tres primeros productos aparecen en la pantalla de Alice. Cada aparición cuenta como una **impresión**. Alice hace clic en los calcetines y los compra dos minutos después.

| Producto | Qué observó la aplicación |
| --- | --- |
| Zapatillas Pro y reloj GPS | Aparecieron en pantalla y no recibieron clics. Se desconoce el motivo. |
| Calcetines | Aparecieron en pantalla, recibieron un clic y Alice los compró. |
| Gel energético y zapatillas Lite | Llegaron a la aplicación, pero no aparecieron en pantalla. Quedan fuera del recuento de impresiones sin clic. |

La próxima vez que Alice actualice la pantalla, la tienda podrá ocultar esos calcetines gracias al historial de compras actualizado. Más adelante podrá relacionar las impresiones con los clics y las compras mediante los identificadores de solicitud y producto. Estos ejemplos sirven para entrenar al modelo y mejorar sus predicciones en futuras visitas.

Para saber cómo se eligen los candidatos, empieza por el [filtrado colaborativo](./fundamentals/collaborative-filtering). Para profundizar, explora los [datos de entrenamiento](./evaluation-and-serving/feature-engineering-and-data), la [búsqueda rápida](./evaluation-and-serving/serving-architecture-and-ann) o el [laboratorio de Python](./practical-tutorials/hands-on-mini-recsys).
