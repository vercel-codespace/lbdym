---
sidebar_position: 2
---

# Recomendación en E-Commerce

Los sistemas de recomendación de comercio electrónico (como Amazon, Taobao o tiendas en Shopify) impulsan directamente el **Valor Bruto de Mercancía (GMV)**, la tasa de conversión y el valor promedio del pedido en múltiples puntos de contacto de compra.

## Puntos de Contacto de Negocio y Diferencias de Intención

A diferencia de una aplicación de video con un solo feed, el comercio electrónico requiere adaptar el algoritmo a la intención del usuario en cada página:

| Punto de Contacto | Intención del Usuario | Estrategia Principal de Recuperación | Objetivo Clave de Ranking |
| --- | --- | --- | --- |
| **Feed de Inicio («Te puede gustar»)** | Exploración / Descubrimiento | Dos Torres multi-interés, ItemCF, Popularidad | `pCTR × pCVR × Price^α` + Diversidad |
| **Página de Detalle de Producto (PDP)** | Comparación de alternativas | ItemCF (co-visualización), similitud visual/textual | Relevancia de sustitutos + coincidencia de precio |
| **Carrito de Compras / Checkout** | Completar una cesta | Reglas de co-compra, Grafo/ItemCF complementario | CVR de venta cruzada complementaria |
| **Poscompra / Correo Electrónico** | Reposición / Venta adicional | Modelo de ciclo de recompra + accesorios | Retención y CVR de repetición |

## Desafíos Algorítmicos Centrales y Soluciones

### 1. Embudo de Conversión Multietapa y Sesgo de Selección de Muestras

En el comercio electrónico, los usuarios siguen `Impresión → Clic → Añadir al Carrito → Compra`. Un modelo ingenuo de CVR entrenado **únicamente sobre ítems clicados** sufre de **Sesgo de Selección de Muestras (SSB)** porque el servicio online puntúa *todos los ítems impresos*, no solo los clicados.

**Solución — ESMM (Entire Space Multi-Task Model)**:
Entrenar conjuntamente sobre **todo el espacio de impresiones** aplicando la regla de la cadena de probabilidades:

```text
pCTCVR = p(click = 1, purchase = 1 | x) = pCTR(x) × pCVR(x)
```

- La Tarea 1 predice `pCTR` sobre todas las impresiones.
- La Tarea 2 predice `pCTCVR` sobre todas las impresiones multiplicando las salidas de la torre de CTR y la torre de CVR.
- La subred de CVR comparte embeddings con CTR y aprende sobre la distribución completa de impresiones sin sesgo de selección ni dispersión severa de datos.

### 2. Comportamiento de Usuario con Múltiples Intereses

Un comprador puede buscar simultáneamente pañales para bebé, teclados mecánicos y zapatillas para correr. Promediar todo esto en un solo vector de usuario difumina las tres intenciones.

- **Recuperación (Recall)**: Usar recuperación multi-interés (p. ej., **MIND** o **ComiRec**) que extrae `K` vectores de interés por usuario y consulta el índice ANN con cada vector en paralelo.
- **Ranking**: Usar atención al objetivo **DIN / SIM** para que solo se activen los clics históricos en electrónica al puntuar un teclado candidato.

### 3. Sensibilidad al Precio y Optimización de Valor

Optimizar el CTR puro favorece artículos baratos y llamativos; optimizar únicamente `pCTR × pCVR × price` favorece artículos costosos que nadie compra. Los sistemas en producción ajustan una fórmula de valor amortiguada:

```text
score(u, i) = pCTR^α · pCVR^β · (price_i)^γ · margin_boost(i)
```

donde `γ` (a menudo `0.2`–`0.5`) equilibra el GMV frente al volumen de conversiones, y las características de afinidad de precio a nivel de usuario (`price_i / user_avg_order_price`) ajustan los ítems al presupuesto de cada comprador.

## Reglas Prácticas de Negocio en el Re-ranking

El re-ranking en e-commerce aplica restricciones operativas estrictas antes de mostrar los resultados:

1. **Filtro de Inventario y Cumplimiento**: Descartar de inmediato los SKU sin stock o los ítems que no puedan enviarse a la región del usuario.
2. **Deduplicación de Compras**: Suprimir productos idénticos o casi idénticos tras una compra (p. ej., no seguir recomendando refrigeradores después de que el usuario acaba de comprar uno —cambiar a accesorios en su lugar—, permitiendo al mismo tiempo repetir consumibles como granos de café).
3. **Dispersión de Precios y Categorías**: Evitar llenar toda la primera pantalla con 8 camisetas blancas idénticas; aplicar límites de diversidad por marca, tienda y subcategoría.
4. **Equidad entre Comerciantes y Promociones**: Mezclar ranuras promocionales o patrocinadas con ranuras orgánicas bajo resguardos explícitos de tráfico y ROI.

## Lista de Verificación Recomendada para el Despliegue

1. Comienza con **ItemCF de Co-Visualización / Co-Compra** en las páginas de Detalle de Producto y Carrito (ROI positivo más rápido).
2. Añade un **Feed de Inicio personalizado** usando Recuperación Multicanal + ranking con LightGBM/DeepFM sobre `pCTR` y `pCVR`.
3. Introduce **características secuenciales DIN** + **ESMM** para elevar la tasa de conversión en sesiones de alta intención.
4. Incorpora disparadores en tiempo real de carrito/vistas y re-ranking consciente del inventario.

## Referencias

- Ma, X., Zhao, L., Huang, G., et al. (2018). [Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate (ESMM)](https://arxiv.org/abs/1804.07931). *ACM SIGIR 2018*.
- Li, C., Liu, Z., Wu, M., et al. (2019). [Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (MIND)](https://arxiv.org/abs/1904.08030). *CIKM 2019*.
- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
