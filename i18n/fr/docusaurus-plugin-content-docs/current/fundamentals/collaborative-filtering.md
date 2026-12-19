---
sidebar_position: 1
---

# Filtrage collaboratif

Pourquoi proposer un gel énergétique à quelqu’un qui a cliqué sur des chaussures de course ? Le **filtrage collaboratif (CF)** repère des habitudes communes. Voici quatre produits de [l’exemple d’Alice](../first-recommendations). Un `1` indique un clic et un tiret signifie qu’aucun clic n’a été enregistré. Alice n’a peut-être jamais vu le gel.

| Client | Chaussures Pro | Chaussettes de trail | Gel énergétique | Montre GPS |
| --- | --- | --- | --- | --- |
| Alice | 1 | 1 | – | – |
| Bob | 1 | – | 1 | – |
| Carol | 1 | 1 | 1 | 1 |

- **Comparez les lignes pour trouver des clients aux goûts proches (UserCF).** Carol a cliqué sur les deux produits qu’Alice a consultés. Sur quoi d’autre a-t-elle cliqué ? Le gel et la montre sont deux produits à proposer à Alice.
- **Comparez les colonnes pour trouver des produits liés (ItemCF).** Sur les trois personnes qui ont cliqué sur les chaussures Pro, deux ont aussi cliqué sur le gel et une seule sur la montre. D’après ce décompte, le gel est plus étroitement lié aux chaussures.

On peut ainsi relier des produits de catégories différentes. Et si personne n’a encore cliqué sur une nouvelle paire de chaussures ? Le [filtrage basé sur le contenu](./content-based) peut utiliser la description du produit.

## Calcul des scores (facultatif)

Ce tableau est une **matrice d’interactions** `R`. Dans les formules, `R[u, i]` vaut 1 si un clic a été enregistré et 0 sinon. `sim` mesure la ressemblance et `Σ` indique une somme.

### CF basé sur les utilisateurs (UserCF)

Pour chaque voisin de `u` dans le groupe `N(u)` qui a cliqué sur le produit `i`, ajoutez son degré de ressemblance avec `u`.

Comptez les produits que chaque voisin a en commun avec Alice. Bob apporte 1 point au gel et Carol lui en apporte 2, soit `1 + 2 = 3`. Seule Carol contribue au score de la montre, qui vaut donc `2`.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]
```

- **Points forts** : fait émerger des éléments inattendus (*sérendipité*) et socialement pertinents (bien adapté aux actualités ou aux flux sociaux).
- **Limites** : les matrices de similarité entre utilisateurs passent mal à l'échelle lorsque le nombre d'utilisateurs dépasse largement le nombre d'éléments (`|U| >> |I|`), et les goûts individuels évoluent rapidement.

### CF basé sur les éléments (ItemCF)

Additionnez les degrés de ressemblance entre le produit candidat `i` et chaque produit `j` de l’historique de clics `H(u)`.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j)
```

En comptant les clients en commun avec les chaussures puis avec les chaussettes, le gel obtient `2 + 1 = 3` points et la montre `1 + 1 = 2`. Les mesures suivantes ajustent le poids de chaque correspondance.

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
        if not items:
            continue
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
