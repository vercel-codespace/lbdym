---
sidebar_position: 4
---

# Feeds de Noticias y Redes Sociales

Los agregadores de noticias (como Google News o Toutiao) y los feeds sociales (como X, LinkedIn o Reddit) combinan **sensibilidad extrema al tiempo**, **contexto textual y social rico** y **estrictos requisitos editoriales y de diversidad**.

## Características Únicas de los Feeds de Noticias y Redes Sociales

1. **Vida Media Corta del Ítem**: Una noticia de última hora o una publicación en tendencia alcanza su pico en horas y queda obsoleta en 24–48 horas. Los embeddings colaborativos basados solo en ID no pueden converger lo suficientemente rápido antes de que el artículo expire.
2. **Señales del Grafo Social**: En redes sociales, *quién* publicó, dio me gusta o republicó un ítem suele ser tan predictivo como el contenido mismo.
3. **Riesgos de Clickbait y Burbuja de Filtro**: Optimizar el CTR puro premia titulares sensacionalistas y polariza los feeds, dañando la confianza y la retención del usuario a largo plazo.

## Diseño Práctico del Sistema

### 1. Recuperación Híbrida que Combina Frescura, Contenido y Grafo Social

| Canal de Recuperación | Mecanismo | Rol en el Feed |
| --- | --- | --- |
| **Recuperación de Contenido / Semántica** | Codificador de texto preentrenado (título + cuerpo + etiquetas de entidades) → búsqueda ANN | Sirve de inmediato artículos recién publicados con cero clics |
| **Recuperación Social / Grafo de Seguidos** | Publicaciones de autores seguidos + interacciones de amigos a 2 saltos | Relevancia social de alta confianza |
| **Última Hora / Tendencias Locales** | Puntuación de velocidad con decaimiento temporal por región y tema | Garantiza que los usuarios no se pierdan noticias importantes de última hora |
| **Recuperación Colaborativa** | ItemCF / Dos Torres de ventana reciente (interacciones de las últimas 24–72 h) | Captura patrones de interés entre temas |

### 2. Puntuación con Decaimiento Temporal y Características de Frescura

Incluye siempre características explícitas de antigüedad del ítem (`age_hours`, `log(1 + age_minutes)`) dentro del modelo de ranking **y** aplica un decaimiento temporal controlado en el momento de la puntuación:

```text
freshness_factor(age) = 1 / (1 + age_hours / half_life)^p
```

- Las noticias de última hora utilizan una `half_life` corta (p. ej., 4–12 horas).
- Los ensayos atemporales o artículos técnicos utilizan una `half_life` más larga (p. ej., 3–7 días).

### 3. Combatir el Clickbait con Tiempo de Permanencia y Señales de Calidad

En lugar de optimizar la probabilidad bruta de clic (`pCTR`), combina clics con señales de **consumo significativo**:

- **Clic Efectivo (Permanencia Larga)**: Define una etiqueta positiva solo cuando `click = 1 AND dwell_time > threshold` (ajustado según el número de palabras del artículo).
- **Calidad de la Interacción**: Predice `pBookmark`, `pShare`, `pComment` y penaliza `pBounce` (clic y salida en menos de 3 segundos).
- **Puntuación de Autoridad de la Fuente**: Incorpora la confiabilidad del medio y clasificadores de calidad de contenido para degradar granjas de baja calidad.

### 4. Bandidos Contextuales para la Exploración de Noticias Recientes

Para artículos de última hora con pocas impresiones, los **Bandidos Contextuales** (como LinUCB o Thompson Sampling) equilibran dinámicamente la explotación de historias conocidas de alto CTR con la exploración de artículos recién publicados para segmentos específicos de usuarios, promoviendo rápidamente a los ganadores a los pocos minutos de su publicación.

### 5. Agrupamiento de Noticias y Diversidad del Feed

Cuando ocurre un evento importante, 30 medios publican artículos casi idénticos. Antes de la presentación final:

- **Agrupamiento de Historias Casi Duplicadas**: Agrupa artículos con alta similitud semántica de embeddings en un solo clúster de evento y muestra únicamente el representante de mayor calidad (o una tarjeta colapsada de «Cobertura completa»).
- **Diversidad de Temas y Perspectivas**: Aplica **MMR** o límites de temas por ventana deslizante para que las 10 primeras posiciones del feed de un usuario abarquen múltiples intereses (p. ej., Tecnología, Finanzas, Deportes, Noticias Locales) en lugar de repetir un solo tema.

## Referencias

- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). *WWW 2010*.
- Wu, C., Wu, F., An, M., et al. (2019). [NPA: Neural News Recommendation with Personalized Attention](https://arxiv.org/abs/1907.05559). *KDD 2019*.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *ACM SIGIR 1998*.
