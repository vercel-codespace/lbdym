---
sidebar_position: 2
---

# Recommandation e-commerce

Les systèmes de recommandation e-commerce (tels qu'Amazon, Taobao ou les boutiques Shopify) pilotent directement le **volume brut de marchandises (GMV)**, le taux de conversion et le panier moyen à travers de multiples points de contact du parcours d'achat.

## Points de contact métier et différences d'intention

Contrairement à une application vidéo à flux unique, l'e-commerce impose d'adapter l'algorithme à l'intention de l'utilisateur sur chaque page :

| Point de contact | Intention utilisateur | Stratégie de récupération principale | Objectif clé de classement |
| --- | --- | --- | --- |
| **Flux d'accueil (« Vous aimerez aussi »)** | Navigation / Découverte | Two-Tower multi-intérêts, ItemCF, Popularité | `pCTR × pCVR × Prix^α` + Diversité |
| **Fiche produit (PDP)** | Comparaison d'alternatives | ItemCF (co-consultation), similarité visuelle/textuelle | Pertinence de substitution + cohérence de prix |
| **Panier / Tunnel de commande** | Compléter un panier | Règles de co-achat, graphe / ItemCF complémentaire | CVR de vente croisée complémentaire |
| **Post-achat / E-mail** | Réapprovisionnement / Montée en gamme | Modèle de cycle de réachat + accessoires | Rétention et CVR de réachat |

## Principaux défis algorithmiques et solutions

### 1. Entonnoir de conversion multi-étapes et biais de sélection d'échantillon

En e-commerce, les utilisateurs suivent le parcours `Impression → Clic → Ajout au panier → Achat`. Un modèle CVR naïf entraîné **uniquement sur les éléments cliqués** souffre de **biais de sélection d'échantillon (*Sample Selection Bias*, SSB)** car le serving en ligne évalue *tous les éléments affichés*, et non les seuls éléments cliqués.

**Solution — ESMM (*Entire Space Multi-Task Model*)** :
Entraîner conjointement sur **l'ensemble de l'espace des impressions** en utilisant la règle de décomposition des probabilités :

```text
pCTCVR = p(click = 1, purchase = 1 | x) = pCTR(x) × pCVR(x)
```

- La tâche 1 prédit `pCTR` sur toutes les impressions.
- La tâche 2 prédit `pCTCVR` sur toutes les impressions en multipliant les sorties de la tour CTR et de la tour CVR.
- Le sous-réseau CVR partage ses embeddings avec CTR et apprend sur toute la distribution des impressions, sans biais de sélection ni parcimonie sévère.

### 2. Comportement utilisateur multi-intérêts

Un acheteur peut simultanément consulter des couches pour bébé, des claviers mécaniques et des chaussures de course. Moyenner ces interactions en un seul vecteur utilisateur brouille les trois intentions.

- **Récupération** : utiliser une récupération multi-intérêts (par ex. **MIND** ou **ComiRec**) qui extrait `K` vecteurs d'intérêt par utilisateur et interroge l'index ANN en parallèle avec chacun d'eux.
- **Classement** : utiliser l'attention ciblée **DIN / SIM** afin que seuls les clics historiques en électronique s'activent lors du scoring d'un clavier candidat.

### 3. Sensibilité au prix et optimisation de la valeur

Optimiser le CTR seul favorise les articles bon marché et racoleurs ; optimiser purement `pCTR × pCVR × prix` favorise des produits très chers que personne n'achète. Les systèmes en production ajustent une formule de valeur amortie :

```text
score(u, i) = pCTR^α · pCVR^β · (price_i)^γ · margin_boost(i)
```

où `γ` (souvent `0.2`–`0.5`) arbitre entre GMV et volume de conversions, et des caractéristiques d'affinité de prix par utilisateur (`price_i / user_avg_order_price`) alignent les produits sur le budget de chaque acheteur.

## Règles métier pratiques dans le reclassement

Le reclassement e-commerce applique des contraintes opérationnelles strictes avant l'affichage des résultats :

1. **Filtre de stock et de livraison** : éliminer immédiatement les SKU en rupture de stock ou non livrables dans la région de l'utilisateur.
2. **Déduplication post-achat** : supprimer les produits identiques ou quasi identiques après un achat (par ex. ne plus recommander de réfrigérateurs juste après que l'utilisateur en a acheté un — basculer vers des accessoires à la place, tout en autorisant la répétition pour les consommables comme le café en grains).
3. **Dispersion par prix et catégorie** : éviter de remplir tout le premier écran avec 8 T-shirts blancs identiques ; imposer des plafonds de diversité par marque, boutique et sous-catégorie.
4. **Équité marchands et promotions** : combiner emplacements promotionnels/sponsorisés et emplacements organiques sous des garde-fous explicites de trafic et de ROI.

## Liste de contrôle de déploiement recommandée

1. Commencer par un **ItemCF de co-consultation / co-achat** sur les fiches produits et le panier (ROI positif le plus rapide).
2. Ajouter un **flux d'accueil personnalisé** avec récupération multi-canaux + classement LightGBM/DeepFM sur `pCTR` et `pCVR`.
3. Introduire des **caractéristiques séquentielles DIN** + **ESMM** pour augmenter le taux de conversion sur les sessions à forte intention.
4. Superposer des déclencheurs temps réel panier/consultation et un reclassement tenant compte des stocks.

## Références

- Ma, X., Zhao, L., Huang, G., et al. (2018). [Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate (ESMM)](https://arxiv.org/abs/1804.07931). *ACM SIGIR 2018*.
- Li, C., Liu, Z., Wu, M., et al. (2019). [Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (MIND)](https://arxiv.org/abs/1904.08030). *CIKM 2019*.
- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
