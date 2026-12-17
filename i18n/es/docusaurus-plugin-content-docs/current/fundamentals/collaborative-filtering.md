---
sidebar_position: 1
---

# Filtrado Colaborativo

El **Filtrado Colaborativo (CF)** realiza predicciones basándose únicamente en las interacciones históricas entre usuarios e ítems, sin requerir metadatos explícitos de los ítems. La suposición fundamental es que los usuarios que coincidieron en el pasado volverán a coincidir en el futuro, y que los ítems con los que interactúan usuarios similares están relacionados entre sí.

## Métodos Basados en Vecindario

Los métodos basados en vecindario calculan similitudes directamente a partir de la matriz de interacciones usuario–ítem `R`, donde `R[u, i]` representa la retroalimentación del usuario `u` sobre el ítem `i`.

### Filtrado Colaborativo Basado en Usuarios (UserCF)

UserCF busca usuarios cuyos historiales de interacción se parecen al del usuario objetivo `u`, y luego recomienda ítems que gustaron a esos vecinos y que `u` aún no ha visto.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]  /  Σ_{v ∈ N(u)} |sim(u, v)|
```

- **Fortalezas**: Descubre ítems serendípicos y socialmente alineados (muy adecuado para feeds de noticias o redes sociales).
- **Limitaciones**: Las matrices de similitud entre usuarios escalan mal cuando el número de usuarios es mucho mayor que el de ítems (`|U| >> |I|`), y los gustos individuales de los usuarios cambian rápidamente.

### Filtrado Colaborativo Basado en Ítems (ItemCF)

ItemCF calcula la similitud entre pares de ítems en función de los usuarios coincidentes y luego recomienda ítems similares a aquellos con los que el usuario objetivo ya interactuó.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j) · R[u, j]  /  Σ_{j ∈ H(u)} |sim(i, j)|
```

donde `H(u)` es el conjunto de ítems en el historial del usuario `u`.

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
