---
sidebar_position: 4
---

# Architecture de serving en ligne et recherche vectorielle (ANN)

Un excellent modèle hors ligne ne crée aucune valeur s'il expire (*timeout*) en production. Les systèmes de recommandation en production répartissent le travail sur **trois niveaux de vitesse** — Hors ligne (*Offline*), Quasi temps réel (*Nearline*) et En ligne (*Online*) — afin que les calculs lourds s'exécutent à l'avance tandis que les requêtes utilisateur restent sous la barre des `100 ms`.

## L'architecture de serving en trois niveaux

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ NIVEAU HORS LIGNE (Heures / Quotidien : Spark, Hive, PyTorch / TF)      │
│  - Entraîner les modèles de récupération et de classement sur les logs  │
│  - Exporter les embeddings d'éléments -> construire l'index ANN         │
│  - Calculer les tables ItemCF et les statistiques 7 j / 30 j            │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ poids des modèles et index              │ caractéristiques batch
                ▼                                         ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│ NIVEAU QUASI TEMPS RÉEL       │         │ COUCHE EN LIGNE (FEATURES &   │
│ (Secondes : Kafka + Flink)    │────────▶│ INDEX)                        │
│  - MAJ N derniers clics       │         │  - Feature Store (Redis/KV)   │
│  - MAJ filtre des déjà vus    │         │  - Index ANN (FAISS/Milvus)   │
│  - Indexer les nouveaux items │         │  - Métadonnées & stock items  │
└───────────────▲───────────────┘         └───────────────┬───────────────┘
                │ événements d'impression et d'action     │ lecture faible latence
                │                                         ▼
┌───────────────┴─────────────────────────────────────────────────────────┐
│ NIVEAU SERVING EN LIGNE (< 100 ms : Go / C++ / Rust + ONNX / Triton)    │
│  Requête -> Features -> Récupération // -> Classement -> Reclassement   │
└─────────────────────────────────────────────────────────────────────────┘
```

### Pourquoi trois niveaux ?

- **Hors ligne (*Offline*)** gère les volumes massifs de données (milliards de lignes, entraînement GPU, génération d'embeddings sur l'ensemble du catalogue).
- **Quasi temps réel (*Nearline*)** assure la fraîcheur (mise à jour de l'intention utilisateur en 1 à 5 secondes après un clic et indexation des nouveaux éléments en quelques minutes).
- **En ligne (*Online*)** se concentre exclusivement sur les lectures ultra-rapides, l'inférence par batch et les règles métier déterministes.

## Recherche vectorielle approchée des plus proches voisins (ANN)

Dans la [Récupération Two-Tower](../deep-learning/two-tower-retrieval), la tour utilisateur produit un vecteur `v_u` de dimension `d` (par ex. `d = 64` ou `128`) au moment de la requête, et le système recherche parmi des millions de vecteurs d'éléments précalculés `{v_i}`.

Une recherche exacte par force brute a une complexité en `O(N · d)` et devient trop lente dès plusieurs millions d'éléments. Les **index ANN** échangent une infime baisse du rappel exact (par ex. 95 %–99 % du Top-K exact) contre une latence `10x–1000x` plus faible.

### Choisir un index ANN

| Type d'index | Fonctionnement | Forces | Faiblesses | Idéal pour |
| --- | --- | --- | --- | --- |
| **Flat (Exact)** | Produit scalaire / L2 par force brute | 100 % de rappel, aucun coût de construction d'index | Lent au-delà de ~100 k vecteurs | Petits catalogues (`< 100k` éléments) ou évaluation de référence |
| **IVF-Flat** | Partitions K-means (`nlist`) ; explore les `nprobe` clusters les plus proches | Faible surcoût mémoire, compromis vitesse/rappel facile à ajuster | Nécessite une étape d'entraînement ; plus lent que HNSW à très haut rappel | Catalogues moyens à grands (`100k–10M`) |
| **IVF-PQ** | IVF + quantification par produit (compresse les vecteurs en codes courts) | Empreinte RAM `4x–16x` plus réduite | Rappel inférieur sans rescoring avec les vecteurs exacts | Très grands catalogues (`10M–1B`) sous forte contrainte RAM |
| **HNSW** | Graphe de proximité navigable multicouche | Requêtes très rapides (`1–5 ms`) et rappel élevé (`> 98%`) | Consommation RAM plus élevée ; suppressions/mises à jour plus lentes | La plupart des charges de récupération en production (`100k–50M`) |
| **ScaNN** | Quantification anisotrope optimisée pour le produit scalaire | Compromis vitesse/rappel à l'état de l'art pour le produit scalaire maximal (MIPS) | Réglage plus spécialisé | Récupération par produit scalaire à grande échelle |

### Exemple minimal FAISS HNSW (Python)

```python
import faiss
import numpy as np

dim = 64
num_items = 100_000

# Embeddings d'éléments précalculés et normalisés L2 issus de la tour d'éléments
rng = np.random.default_rng(42)
item_vecs = rng.standard_normal((num_items, dim)).astype("float32")
faiss.normalize_L2(item_vecs)

# Construction d'un index HNSW par produit scalaire (= similarité cosinus après norme L2)
index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 128
index.add(item_vecs)

# Requête en ligne : recherche des Top-200 éléments pour un embedding utilisateur
index.hnsw.efSearch = 64
user_vec = rng.standard_normal((1, dim)).astype("float32")
faiss.normalize_L2(user_vec)

scores, item_ids = index.search(user_vec, 200)
print("Top-5 retrieved item IDs:", item_ids[0][:5])
```

### Conseils pratiques pour l'ANN

- **Filtrage par métadonnées** : si les utilisateurs filtrent par `country`, `language` ou `in_stock = true`, sur-récupérez des candidats (par ex. demandez un Top-500 avant post-filtrage) ou utilisez une recherche vectorielle filtrée (Milvus, Qdrant, Vespa) pour ne jamais renvoyer de résultats vides.
- **Mises à jour d'index à chaud (*hot-swap*)** : construisez le nouvel index ANN hors ligne ou sur un shard miroir, vérifiez le rappel sur un jeu de requêtes de référence, puis permutez atomiquement les pointeurs sans bloquer le trafic en direct.

## Budget de latence et dégradation gracieuse

N'attendez jamais une panne en production pour concevoir vos délais d'expiration. Allouez explicitement des **budgets et timeouts par étape** :

| Étape | P50 cible | Budget timeout | Repli en cas de timeout |
| --- | --- | --- | --- |
| Lecture du Feature Store | `5 ms` | `15 ms` | Utiliser le profil utilisateur par défaut/en cache et les a priori populaires |
| Récupération multi-canaux | `15 ms` | `30 ms` | Poursuivre avec les canaux de récupération ayant répondu à temps |
| Inférence du classement fin | `25 ms` | `45 ms` | Basculer sur les scores du pré-classement ou sur un GBDT léger |
| Reclassement et filtrage | `8 ms` | `15 ms` | Appliquer une déduplication minimale et renvoyer les meilleurs scores |
| **Total de bout en bout** | **`~55 ms`** | **`100 ms`** | **Servir un fil tendance/éditorial en cache (jamais d'HTTP 500)** |

### Optimisations de latence à fort impact

1. **Scoring par batch des candidats** : envoyez les `100` candidats d'une requête dans un seul appel matriciel groupé vers ONNX Runtime / TensorRT / Triton au lieu de 100 appels RPC individuels.
2. **Mutualisation des calculs côté utilisateur** : calculez les caractéristiques de la tour utilisateur ou les embeddings d'historique **une seule fois par requête**, puis diffusez-les (*broadcast*) sur l'ensemble des `M` candidats au lieu de les recalculer `M` fois.
3. **Mise en cache locale des éléments populaires** : conservez les 5 % d'éléments les plus sollicités (qui couvrent souvent 60 % à 80 % du trafic) dans un cache LRU en mémoire locale afin de réduire fortement les QPS sur Redis.
4. **Disjoncteurs (*Circuit Breakers*) et délestage** : lors de pics extrêmes de trafic, réduisez dynamiquement le nombre de candidats envoyés au classement fin (par ex. de `200` à `60`) pour protéger proprement la latence P99.

## Références

- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
- Guo, R., et al. (2020). [Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)](https://arxiv.org/abs/1908.10396). *ICML 2020*.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media.
