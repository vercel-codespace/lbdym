---
sidebar_position: 1
slug: /intro
sidebar_label: Empieza aquí
---

# ¿Qué es un sistema de recomendación?

Alice abre la aplicación de una tienda de deportes. Todavía no ha escrito nada en el buscador y ya le aparece un reloj GPS en la primera fila. ¿Cómo ha llegado hasta ahí?

Un **sistema de recomendación** (o **RecSys**) elige qué sugerir y en qué orden. Una aplicación de música lo hace cuando elige la siguiente canción. Una tienda lo hace al llenar los dos espacios bajo «Quizá te guste».

Puedes [elegir tú los dos productos para Alice](./first-recommendations). Solo necesitas saber sumar.

## ¿Qué sabe la tienda?

En un sistema de recomendación, la persona que recibe las sugerencias es el **usuario**. Cada cosa que se le puede sugerir es un **ítem**, en este caso un producto. El conjunto de todos los productos forma el **catálogo**.

Alice hizo clic en unas zapatillas Pro y en unos calcetines de trail. Cada clic es una **interacción** entre un usuario y un producto. ¿Qué podemos deducir de su comportamiento?

| Qué ocurrió | Qué puede deducir la tienda |
| --- | --- |
| Alice dio cinco estrellas a los calcetines. | Expresó directamente una preferencia. Es una señal de **retroalimentación explícita**. |
| Alice hizo clic en las zapatillas. | Puede que le gusten o que solo quiera consultar el precio. Es una señal de **retroalimentación implícita**. |
| Alice nunca hizo clic en el reloj. | ¿Llegó a verlo? La ausencia de un clic por sí sola dice muy poco. |

La situación también importa. Puede que hoy Alice esté buscando un regalo. Una recomendación es una predicción de lo que le podría resultar útil **en este momento**.

## ¿Por qué un reloj?

Imagina tres maneras de llenar los mismos dos espacios.

| Regla | Posible sugerencia | Motivo |
| --- | --- | --- |
| Mostrar lo más popular | Una esterilla de yoga | Muchas personas hicieron clic en ella esta semana. |
| Comparar características de los productos | Unas zapatillas Lite | Pertenecen a la misma categoría que las Pro en las que hizo clic Alice. |
| Buscar intereses comunes | Un reloj GPS | Otras personas que hicieron clic en las mismas zapatillas y calcetines también hicieron clic en el reloj. |

La primera regla da las mismas sugerencias a todo el mundo. Sirve como **punto de referencia**, un método sencillo con el que comparar otros. También funciona cuando no sabemos nada de un visitante nuevo, un problema llamado [arranque en frío](./evaluation-and-serving/cold-start-and-reranking).

Las otras dos reglas **personalizan** la lista para Alice. Comparar las características de los productos se llama [filtrado basado en contenido](./fundamentals/content-based). Buscar patrones en las acciones de las personas se llama [filtrado colaborativo](./fundamentals/collaborative-filtering). Una tienda puede combinar ambos métodos.

## ¿Cómo decide la tienda qué mostrar?

1. La **recuperación** reúne una lista breve de opciones, llamadas **candidatos**. El reloj entra en la lista gracias a esos clics en común.
2. La **clasificación** asigna puntos a los candidatos y los ordena de mayor a menor puntuación. El objetivo de la tienda importa. Un producto que recibe clics por curiosidad podría bajar de puesto si el objetivo es conseguir compras.
3. Al **reordenar** se tiene en cuenta la lista completa. Si las dos primeras sugerencias fueran zapatillas casi idénticas, la tienda podría cambiar una de ellas por el reloj para ofrecer más variedad.

Una vez que la tienda muestra la lista, las acciones de Alice pueden orientar las sugerencias futuras. Hay un riesgo. Si la tienda siempre muestra zapatillas, Alice tendrá muchas más oportunidades de hacer clic en zapatillas que en relojes. La tienda puede acabar cada vez más convencida de una preferencia que nunca llegó a comprobar.

## Cómo continuar

1. [Haz tus primeras recomendaciones](./first-recommendations) contando clics. Cambia una regla y observa qué producto ocupa el segundo lugar.
2. [Sigue una solicitud en una tienda más grande](./request-walkthrough) y descubre cómo se pasa de dos millones de productos a cinco.
3. [Comprueba los resultados](./evaluation-and-serving/evaluation-metrics) con los clics de Alice de la semana siguiente.

Si sabes algo de Python, prueba el [laboratorio práctico](./practical-tutorials/hands-on-mini-recsys). Puedes consultar los términos que no conozcas en el [glosario](./glossary).

<details>
<summary>Explora las guías técnicas</summary>

- **Aprender de las interacciones pasadas** · [Factorización de matrices](./fundamentals/matrix-factorization), [recuperación con dos torres](./deep-learning/two-tower-retrieval), [predicción de clics](./deep-learning/ctr-ranking) y [recomendación secuencial](./deep-learning/sequential-recommendation)
- **Mantener un servicio en funcionamiento** · [Datos de entrenamiento](./evaluation-and-serving/feature-engineering-and-data), [búsqueda rápida](./evaluation-and-serving/serving-architecture-and-ann), [sesgos y resolución de problemas](./evaluation-and-serving/debugging-and-biases)
- **Crear un sistema** · [Guía de implementación](./practical-tutorials/end-to-end-implementation), [comercio electrónico](./practical-tutorials/ecommerce-recommendation), [vídeos cortos](./practical-tutorials/short-video-feed), [noticias y redes sociales](./practical-tutorials/news-and-social-feed)
- **Para saber más** · [Artículos, libros y conjuntos de datos](./references)

</details>
