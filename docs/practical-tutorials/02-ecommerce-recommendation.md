---
sidebar_position: 2
---

# E-Commerce Recommendation

E-commerce recommendation systems (such as Amazon, Taobao, or Shopify storefronts) directly drive **Gross Merchandise Value (GMV)**, conversion rate, and average order value across multiple shopping touchpoints.

## Business Touchpoints & Intent Differences

Unlike a single-feed video app, e-commerce requires tailoring the algorithm to each page's user intent:

| Touchpoint | User Intent | Primary Retrieval Strategy | Key Ranking Objective |
| --- | --- | --- | --- |
| **Homepage Feed ("Guess You Like")** | Browsing / Discovery | Multi-interest Two-Tower, ItemCF, Popularity | `pCTR × pCVR × Price^α` + Diversity |
| **Product Detail Page (PDP)** | Comparing alternatives | ItemCF (co-view), visual/text similarity | Substitute relevance + price match |
| **Shopping Cart / Checkout** | Completing a basket | Co-purchase rules, complementary Graph/ItemCF | Complementary cross-sell CVR |
| **Post-Purchase / Email** | Replenishment / Upsell | Repeat-purchase cycle model + accessories | Retention & repeat CVR |

## Core Algorithmic Challenges & Solutions

### 1. Multi-Step Conversion Funnel & Sample Selection Bias

In e-commerce, users follow `Impression → Click → Add-to-Cart → Purchase`. A naive CVR model trained **only on clicked items** suffers from **Sample Selection Bias (SSB)** because online serving scores *all impressed items*, not just clicked ones.

**Solution — ESMM (Entire Space Multi-Task Model)**:
Train jointly over the **entire impression space** using the probability chain rule:

```text
pCTCVR = p(click = 1, purchase = 1 | x) = pCTR(x) × pCVR(x)
```

- Task 1 predicts `pCTR` on all impressions.
- Task 2 predicts `pCTCVR` on all impressions by multiplying the CTR tower and CVR tower outputs.
- The CVR sub-network shares embeddings with CTR and learns across the full impression distribution without selection bias or severe data sparsity.

### 2. Multi-Interest User Behavior

A shopper may simultaneously browse baby diapers, mechanical keyboards, and running shoes. Averaging these into one user vector blurs all three intents.

- **Recall**: Use multi-interest retrieval (e.g., **MIND** or **ComiRec**) that extracts `K` interest vectors per user and queries the ANN index with each vector in parallel.
- **Ranking**: Use **DIN / SIM** target attention so only historical electronics clicks activate when scoring a candidate keyboard.

### 3. Price Sensitivity & Value Optimization

Optimizing pure CTR favors cheap, flashy items; optimizing pure `pCTR × pCVR × price` favors expensive items nobody buys. Production systems tune a dampened value formula:

```text
score(u, i) = pCTR^α · pCVR^β · (price_i)^γ · margin_boost(i)
```

where `γ` (often `0.2`–`0.5`) balances GMV against conversion volume, and user-level price affinity features (`price_i / user_avg_order_price`) match items to each shopper's budget.

## Practical Business Rules in Re-ranking

E-commerce re-ranking enforces strict operational constraints before rendering results:

1. **Inventory & Fulfillment Filter**: Immediately drop out-of-stock SKUs or items unable to ship to the user's region.
2. **Purchase Deduplication**: Suppress exact or near-identical products after purchase (e.g., do not keep recommending refrigerators after the user just bought one—switch to accessories instead, while still allowing consumables like coffee beans to repeat).
3. **Price & Category Scattering**: Avoid filling the entire first screen with 8 identical white T-shirts; enforce brand, shop, and sub-category diversity caps.
4. **Merchant Fairness & Promotions**: Blend promotional/sponsored slots with organic slots under explicit traffic and ROI guardrails.

## Recommended Rollout Checklist

1. Start with **Co-View / Co-Purchase ItemCF** on Product Detail and Cart pages (fastest positive ROI).
2. Add **personalized Homepage Feed** using Multi-Channel Recall + LightGBM/DeepFM ranking on `pCTR` and `pCVR`.
3. Introduce **DIN sequence features** + **ESMM** to lift conversion rate on high-intent sessions.
4. Layer on real-time cart/view triggers and inventory-aware re-ranking.

## References

- Ma, X., Zhao, L., Huang, G., et al. (2018). [Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate (ESMM)](https://arxiv.org/abs/1804.07931). *ACM SIGIR 2018*.
- Li, C., Liu, Z., Wu, M., et al. (2019). [Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (MIND)](https://arxiv.org/abs/1904.08030). *CIKM 2019*.
- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
