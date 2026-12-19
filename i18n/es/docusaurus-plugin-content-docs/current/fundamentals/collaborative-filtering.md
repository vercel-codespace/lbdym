---
sidebar_position: 1
---

# Filtrado Colaborativo

¿Por qué recomendar un gel energético a alguien que hizo clic en unas zapatillas? El **filtrado colaborativo (CF)** busca patrones en el comportamiento de las personas. Veamos cuatro productos del [ejemplo de Alice](../first-recommendations). Un `1` indica un clic y un guion indica que no se registró ninguno. Quizá Alice nunca vio el gel.

| Persona | Zapatillas Pro | Calcetines de trail | Gel energético | Reloj GPS |
| --- | --- | --- | --- | --- |
| Alice | 1 | 1 | – | – |
| Bob | 1 | – | 1 | – |
| Carol | 1 | 1 | 1 | 1 |

- **Compara filas para encontrar personas con gustos parecidos (UserCF).** Carol hizo clic en los dos productos que consultó Alice. ¿En qué más hizo clic? Tanto el gel como el reloj son candidatos para Alice.
- **Compara columnas para encontrar productos relacionados (ItemCF).** De las tres personas que hicieron clic en las zapatillas Pro, dos también hicieron clic en el gel y solo una en el reloj. Según este recuento, el gel tiene una relación más estrecha con las zapatillas.

Así se descubren relaciones entre categorías. ¿Y si nadie ha hecho clic en unas zapatillas nuevas? El [filtrado basado en contenido](./content-based) puede utilizar la descripción del producto.

## Cómo se calculan las puntuaciones (opcional)

La tabla es una **matriz de interacciones** `R`. En las fórmulas, `R[u, i]` vale 1 si se registró un clic y 0 en caso contrario. `sim` mide el parecido y `Σ` indica una suma.

### Filtrado Colaborativo Basado en Usuarios (UserCF)

Por cada vecino de `u` en el grupo `N(u)` que hizo clic en el producto `i`, suma su similitud con `u`.

Cuenta los productos que cada vecino tiene en común con Alice. Bob aporta 1 punto y Carol aporta 2 al gel, que suma `1 + 2 = 3`. Solo Carol aporta puntos al reloj, que obtiene `2`.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]
```

- **Fortalezas**: Descubre ítems serendípicos y socialmente alineados (muy adecuado para feeds de noticias o redes sociales).
- **Limitaciones**: Las matrices de similitud entre usuarios escalan mal cuando el número de usuarios es mucho mayor que el de ítems (`|U| >> |I|`), y los gustos individuales de los usuarios cambian rápidamente.

### Filtrado Colaborativo Basado en Ítems (ItemCF)

Suma la similitud entre el candidato `i` y cada producto `j` del historial de clics `H(u)`.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j)
```

Si contamos los usuarios en común con las zapatillas y con los calcetines, el gel obtiene `2 + 1 = 3` puntos y el reloj `1 + 1 = 2`. Las siguientes medidas ajustan el peso de cada coincidencia.

- **Fortalezas**: Las relaciones entre ítems son más estables en el tiempo que las preferencias de los usuarios, lo que hace que el precálculo offline y la consulta online sean rápidos y explicables («Porque viste X»).
- **Limitaciones**: Tiende a favorecer los ítems populares y puede estrechar las recomendaciones en torno al nicho actual del usuario.

## Métricas de Similitud Comunes

| Métrica | Fórmula | Mejor Uso |
| --- | --- | --- |
| **Similitud Coseno** | `dot(a, b) / (‖a‖ · ‖b‖)` | Vectores de retroalimentación implícita o pesos tipo TF-IDF |
| **Correlación de Pearson** | Coseno sobre calificaciones centradas en la media | Calificaciones explícitas con estrellas (corrige evaluadores estrictos vs. generosos) |
| **Similitud de Jaccard** | `\|A ∩ B\| / \|A ∪ B\|` | Conjuntos binarios de interacción (clicado / no clicado) |
| **Coseno Ponderado por IUF** | Reduce el peso de usuarios activos mediante `1 / log(1 + \|H(u)\|)` | Reducir el ruido de usuarios hiperactivos o bots |

### Manejo del Sesgo de Popularidad (ItemCF-IUF)

El ItemCF ingenuo sobreconecta ítems muy populares porque casi todos los usuarios interactúan con ellos. Existen dos soluciones estándar:

1. **Penalizar a los usuarios activos (Frecuencia Inversa de Usuario, IUF)**: Una interacción compartida de un usuario que hizo clic en 5,000 ítems aporta menos señal que la de uno que hizo clic en 10 ítems.
2. **Normalizar por popularidad del ítem**: Dividir la coocurrencia entre `sqrt(|U(i)| · |U(j)|)` evita que los ítems populares dominen todas las listas de vecinos.

## Ejemplo Mínimo en Python (ItemCF)

```python
from collections import defaultdict
import math


def build_item_similarity(user_histories: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    item_users = defaultdict(int)
    co_counts = defaultdict(lambda: defaultdict(float))

    for items in user_histories.values():
        if not items:
            continue
        # Penalización IUF para usuarios muy activos
        weight = 1.0 / math.log(1.0 + len(items))
        for i in items:
            item_users[i] += 1
            for j in items:
                if i == j:
                    continue
                co_counts[i][j] += weight

    sim = defaultdict(dict)
    for i, neighbors in co_counts.items():
        for j, score in neighbors.items():
            sim[i][j] = score / math.sqrt(item_users[i] * item_users[j])
    return sim
```

## Limitaciones Clave

- **Dispersión de Datos**: Las matrices reales de interacción suelen estar vacías en más de un 99.9%, haciendo que las coincidencias directas sean escasas para ítems de cola larga.
- **Arranque en Frío**: Los usuarios nuevos o ítems nuevos con cero interacciones no pueden emparejarse mediante CF puro.
- **Escalabilidad**: Calcular la similitud exacta entre todos los pares es costoso; los sistemas en producción recurren a índices invertidos, muestreo o recuperación basada en embeddings.

## Referencias

- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). *WWW 2001*.
- Linden, G., Smith, B., & York, J. (2003). [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344). *IEEE Internet Computing*, 7(1), 76–80.
