---
sidebar_position: 1
---

# Filtrage collaboratif

Le **filtrage collaboratif (*Collaborative Filtering*, CF)** effectue des prédictions uniquement à partir des interactions historiques utilisateur–élément, sans nécessiter de métadonnées explicites sur les éléments. L'hypothèse fondamentale est que les utilisateurs qui partageaient les mêmes goûts par le passé continueront à s'accorder à l'avenir, et que les éléments consultés par des utilisateurs similaires sont liés.

## Méthodes basées sur le voisinage

Les méthodes par voisinage calculent directement des similarités à partir de la matrice d'interactions utilisateur–élément `R`, où `R[u, i]` représente le retour de l'utilisateur `u` sur l'élément `i`.

### CF basé sur les utilisateurs (UserCF)

UserCF recherche les utilisateurs dont l'historique d'interactions ressemble à celui de l'utilisateur cible `u`, puis recommande les éléments appréciés par ces voisins que `u` n'a pas encore vus.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]  /  Σ_{v ∈ N(u)} |sim(u, v)|
```

- **Points forts** : fait émerger des éléments inattendus (*sérendipité*) et socialement pertinents (bien adapté aux actualités ou aux flux sociaux).
- **Limites** : les matrices de similarité entre utilisateurs passent mal à l'échelle lorsque le nombre d'utilisateurs dépasse largement le nombre d'éléments (`|U| >> |I|`), et les goûts individuels évoluent rapidement.

### CF basé sur les éléments (ItemCF)

ItemCF calcule la similarité entre paires d'éléments en fonction des utilisateurs en commun, puis recommande des éléments similaires à ceux avec lesquels l'utilisateur cible a déjà interagi.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j) · R[u, j]  /  Σ_{j ∈ H(u)} |sim(i, j)|
```

où `H(u)` désigne l'ensemble des éléments dans l'historique de l'utilisateur `u`.

- **Points forts** : les relations entre éléments sont plus stables dans le temps que les préférences utilisateur, ce qui rend le précalcul hors ligne et la recherche en ligne rapides et explicables (« Parce que vous avez regardé X »).
- **Limites** : tend à favoriser les éléments populaires et peut enfermer les recommandations dans la niche existante d'un utilisateur.

## Mesures de similarité courantes

| Métrique | Formule | Usage privilégié |
| --- | --- | --- |
| **Similarité cosinus** | `dot(a, b) / (‖a‖ · ‖b‖)` | Vecteurs de retour implicite ou pondérations de type TF-IDF |
| **Corrélation de Pearson** | Cosinus sur les notes centrées sur la moyenne | Notes explicites en étoiles (corrige les évaluateurs sévères vs indulgents) |
| **Similarité de Jaccard** | `\|A ∩ B\| / \|A ∪ B\|` | Ensembles d'interactions binaires (cliqué / non cliqué) |
| **Cosinus pondéré par IUF** | Réduit le poids des utilisateurs actifs par `1 / log(1 + \|H(u)\|)` | Réduction du bruit causé par les utilisateurs hyperactifs ou les bots |

### Gérer le biais de popularité (ItemCF-IUF)

Un ItemCF naïf sur-connecte les éléments très populaires parce que presque tous les utilisateurs interagissent avec eux. Deux correctifs standards existent :

1. **Pénaliser les utilisateurs actifs (*Inverse User Frequency*)** : une interaction partagée provenant d'un utilisateur ayant cliqué sur 5 000 éléments apporte moins de signal qu'une interaction d'un utilisateur ayant cliqué sur 10 éléments.
2. **Normaliser par la popularité des éléments** : diviser la co-occurrence par `sqrt(|U(i)| · |U(j)|)` empêche les éléments populaires de dominer chaque liste de voisins.

## Exemple minimal en Python (ItemCF)

```python
from collections import defaultdict
import math


def build_item_similarity(user_histories: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    item_users = defaultdict(int)
    co_counts = defaultdict(lambda: defaultdict(float))

    for items in user_histories.values():
        # Pénalité IUF pour les utilisateurs très actifs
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

## Principales limites

- **Parcimonie des données** : les matrices d'interaction réelles sont souvent vides à plus de 99,9 %, rendant les chevauchements directs rares pour les éléments de longue traîne.
- **Démarrage à froid (*Cold Start*)** : les nouveaux utilisateurs ou nouveaux éléments sans aucune interaction ne peuvent pas être appariés par un CF pur.
- **Passation à l'échelle** : le calcul exact des similarités toutes paires est coûteux ; les systèmes en production recourent aux index inversés, à l'échantillonnage ou à la récupération par embeddings.

## Références

- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). *WWW 2001*.
- Linden, G., Smith, B., & York, J. (2003). [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344). *IEEE Internet Computing*, 7(1), 76–80.
