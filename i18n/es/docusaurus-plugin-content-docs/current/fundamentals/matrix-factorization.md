---
sidebar_position: 3
---

# Factorización de Matrices

La **Factorización de Matrices (MF)** proyecta tanto a los usuarios como a los ítems en un **espacio de factores latentes** compartido de baja dimensión `k` (normalmente entre 32 y 256). En lugar de memorizar coincidencias dispersas por pares, MF aprende embeddings densos que generalizan hacia pares usuario–ítem nunca observados.

## Formulación Principal

Dada una matriz dispersa de interacciones `R` de forma `|U| × |I|`, la factorización de matrices aproxima cada entrada como el producto interno de un vector latente de usuario `p_u` y un vector latente de ítem `q_i`, a menudo enriquecido con términos de sesgo global y por entidad:

```text
r_hat(u, i) = μ + b_u + b_i + dot(p_u, q_i)
```

- `μ`: Calificación media global o línea base de interacción.
- `b_u`: Sesgo de usuario (captura usuarios que califican sistemáticamente más alto o hacen más clics).
- `b_i`: Sesgo de ítem (captura ítems universalmente populares o de alta calidad).
- `p_u, q_i ∈ R^k`: Vectores latentes aprendidos de preferencias de usuario y atributos del ítem.

## Objetivos de Entrenamiento

### 1. Retroalimentación Explícita (FunkSVD / MF con Sesgos)

Para calificaciones explícitas, se minimiza el error cuadrático regularizado sobre las entradas observadas `(u, i) ∈ Ω`:

```text
L = Σ_{(u, i) ∈ Ω} (r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)
```

Se optimiza mediante **Descenso de Gradiente Estocástico (SGD)** o **Mínimos Cuadrados Alternados (ALS)**.

### 2. Retroalimentación Implícita (ALS Ponderado)

Para señales implícitas (clics, reproducciones, vistas), Hu, Koren y Volinsky formularon un objetivo ponderado por confianza sobre todos los pares usuario–ítem:

- Preferencia binaria: `pref(u, i) = 1` si el usuario `u` interactuó con el ítem `i`, y `0` en caso contrario.
- Peso de confianza: `c(u, i) = 1 + α · count(u, i)` (las interacciones repetidas y más fuertes reciben mayor confianza).

```text
L = Σ_{u, i} c(u, i) · (pref(u, i) - dot(p_u, q_i))^2 + λ · (Σ_u ‖p_u‖^2 + Σ_i ‖q_i‖^2)
```

Dado que fijar `Q` convierte la resolución de cada `p_u` en un problema de regresión ridge con solución en forma cerrada (y viceversa), **ALS** se paraleliza con facilidad en conjuntos de datos masivos.

### 3. Ranking por Pares (BPR-MF)

Las pérdidas puntuales optimizan la precisión de la calificación en lugar del ordenamiento Top-K. **Bayesian Personalized Ranking (BPR)** optimiza directamente el orden relativo muestreando tripletas `(u, i+, i-)`, donde `i+` es un ítem observado e `i-` es un ítem negativo no observado:

```text
L_BPR = - Σ_{(u, i+, i-)} log( σ( score(u, i+) - score(u, i-) ) ) + λ · ‖Θ‖^2
```

donde `σ(x) = 1 / (1 + exp(-x))` es la función sigmoide.

## Paso Mínimo de Actualización SGD (Python)

```python
import numpy as np


def sgd_step(
    u: int,
    i: int,
    rating: float,
    mu: float,
    bu: np.ndarray,
    bi: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr: float = 0.01,
    reg: float = 0.02,
) -> float:
    pred = mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i]))
    err = rating - pred

    bu[u] += lr * (err - reg * bu[u])
    bi[i] += lr * (err - reg * bi[i])

    p_old = P[u].copy()
    P[u] += lr * (err * Q[i] - reg * P[u])
    Q[i] += lr * (err * p_old - reg * Q[i])
    return err * err
```

## Consideraciones Prácticas

- **Ventajas**: Maneja la dispersión mucho mejor que el CF basado en vecindario; produce embeddings compactos listos para una recuperación rápida por vecinos más cercanos.
- **Desventajas**: La MF pura no puede incorporar de forma natural características auxiliares ricas (contexto, hora del día, demografía del usuario, texto del ítem). Las **Máquinas de Factorización (FM)** y los **modelos neuronales de Dos Torres** extienden MF para admitir características auxiliares arbitrarias.

## Referencias

- Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). *IEEE Computer*, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). *IEEE ICDM 2008*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI 2009*.
