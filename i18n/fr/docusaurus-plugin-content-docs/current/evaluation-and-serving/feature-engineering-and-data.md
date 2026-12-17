---
sidebar_position: 3
---

# Ingénierie des caractéristiques, échantillonnage et prévention des fuites de données

Dans les systèmes de recommandation en production, **de meilleures caractéristiques et des données d'entraînement plus propres surpassent régulièrement des architectures de modèles plus complexes**. Un modèle LightGBM ou DeepFM bien conçu sur des caractéristiques propres et temporellement cohérentes battra presque toujours un réseau de neurones sophistiqué entraîné sur des données comportant des fuites ou mal échantillonnées.

## Taxonomie des caractéristiques pour les modèles de classement

Les modèles de classement en production combinent cinq grandes familles de caractéristiques :

| Famille de caractéristiques | Exemples concrets | Stockage / Rafraîchissement |
| --- | --- | --- |
| **Profil utilisateur** | `user_id`, pays, langue, ancienneté du compte, niveau d'activité, affinité historique par catégorie | Hors ligne quotidien + cache en ligne |
| **Attributs d'élément** | `item_id`, catégorie, marque/créateur, tranche de prix, ancienneté de publication, embedding de contenu | Hors ligne / quasi temps réel à la mise à jour |
| **Contexte** | Heure de la journée, jour de la semaine, OS de l'appareil, type de réseau, emplacement/scène (`home_feed`, `detail_page`) | Calculé au moment de la requête |
| **Statistiques / Agrégats** | CTR élément sur 7 jours, impressions élément sur 24 h, taux moyen de complétion du créateur, nombre de clics utilisateur sur 30 jours | Batch à fenêtre glissante + streaming |
| **Croisements utilisateur–élément et séquences** | L'utilisateur a-t-il cliqué sur cette catégorie au cours des 7 derniers jours ? Ratio prix moyen utilisateur / prix de l'élément ; `N` derniers ID d'éléments cliqués | Jointure temps réel au moment du serving |

### Conseils pratiques de prétraitement des caractéristiques

- **Discrétisation (*bucketing*) des variables continues** : les valeurs brutes telles que `price = 49.99` ou `item_age_hours = 312` suivent des distributions à queue lourde. Appliquez une normalisation `log1p(x)` et une discrétisation par quantiles (par ex. 20 intervalles d'effectifs égaux) afin que les réseaux de neurones apprennent des représentations lisses.
- **CTR et taux lissés** : un tout nouvel élément avec `1 clic / 1 impression = 100 % de CTR` induit le modèle en erreur. Utilisez un lissage bayésien (de Laplace) :
  ```text
  smoothed_CTR = (clicks + α · global_CTR) / (impressions + α)
  ```
  où `α` représente la force de l'a priori (par ex. `α = 20`).
- **Gestion des valeurs manquantes et des ID rares** : associez les ID jamais vus ou peu fréquents (par ex. apparaissant moins de 5 fois dans l'entraînement) à un compartiment `<UNK>` dédié ou à des compartiments de hachage afin que le modèle généralise proprement aux éléments froids.

## Construction des exemples d'entraînement et échantillonnage négatif

### 1. Exemples de classement (à partir des journaux d'impressions)

Pour le classement fin (CTR/CVR), les étiquettes d'entraînement proviennent directement des **éléments ayant reçu une impression** :
- **Positif (`y = 1`)** : affiché à l'utilisateur et cliqué (ou acheté / visionné au-delà d'un seuil).
- **Négatif (`y = 0`)** : affiché à l'utilisateur et *non* cliqué.

> **Important** : ne comptez un élément comme impression négative que si l'utilisateur l'a réellement fait défiler ou vu (impression visible / *viewable impression*). Traiter comme négatifs des éléments jamais vus en position n° 50 injecte un bruit d'étiquetage massif.

### 2. Exemples de récupération (choisir les négatifs avec soin)

Les modèles de récupération doivent distinguer les éléments pertinents au sein de tout le catalogue de millions d'articles, pas uniquement parmi les éléments déjà affichés.

| Stratégie | Fonctionnement | Avantages et limites |
| --- | --- | --- |
| **Négatifs aléatoires uniformes** | Tirage aléatoire d'éléments dans le catalogue | Simple à implémenter, mais souvent trop « faciles » (chaussures vs couches) |
| **Négatifs *in-batch*** | Positifs des autres utilisateurs dans le même mini-batch | Très rapide, mais suréchantillonne les éléments populaires — nécessite la **correction de popularité logQ** |
| **Négatifs difficiles (*Hard Negatives*)** | Éléments affichés mais non cliqués, ou éléments bien scorés par ANN lors d'une époque précédente | Affine les frontières de décision ; mélangez ~10 %–20 % de négatifs difficiles avec des négatifs faciles pour éviter les faux négatifs |

### 3. Retour différé (*Delayed Feedback* pour les conversions)

Les clics surviennent en quelques secondes, tandis que les achats ou abonnements peuvent arriver des heures ou des jours plus tard. Si vous entraînez immédiatement sur les journaux du jour, des éléments qui *vont* convertir demain sont étiquetés à tort `y = 0`. Mesures pratiques d'atténuation :
- Attendre une fenêtre d'attribution fixe (par ex. 24 h) pour l'entraînement CVR hors ligne, **ou**
- Utiliser une pondération par importance (*importance weighting*) / une fonction de perte adaptée au retour différé (par ex. ES-DFM) pour les mises à jour CVR en streaming.

## Prévenir les fuites de données et la dérive entraînement–serving

Les fuites de données (*data leakage*) font paraître l'AUC hors ligne artificiellement élevé (par ex. `0,95`) alors que les performances en ligne s'effondrent. Surveillez ces quatre pièges classiques :

### Piège 1 : découpage aléatoire entraînement/test

Découper les interactions au hasard laisse le modèle consulter les clics futurs d'un utilisateur pour prédire ses clics passés.

- **Solution** : utilisez toujours un **découpage temporel** — par exemple, entraînement sur les jours `1..21`, validation sur le jour `22`, test sur le jour `23`.

### Piège 2 : fuite par caractéristiques futures (jointures non temporelles)

Si vous joignez les journaux de clics du mardi avec le *CTR hebdomadaire total* d'un élément calculé du lundi au dimanche, la caractéristique contient déjà l'étiquette du mardi !

- **Solution** : imposez des **jointures temporelles strictes (*point-in-time* / *as-of joins*)**. Chaque caractéristique associée à un événement à l'instant `t` ne doit agréger que des données strictement antérieures à `t`.

```python
# Jointure temporelle conceptuelle (strictement avant event_time)
def get_item_ctr_before(item_events, item_id, event_time, window_sec=86400):
    clicks = 0
    impressions = 0
    for ev in item_events[item_id]:
        if event_time - window_sec <= ev["ts"] < event_time:
            impressions += 1
            clicks += ev["clicked"]
    return (clicks + 20 * 0.05) / (impressions + 20)
```

### Piège 3 : dérive des caractéristiques entre entraînement et serving (*Train–Serve Skew*)

Une requête SQL hors ligne calcule `7d_clicks` différemment du job Flink/Redis en ligne (fuseau horaire différent, valeur par défaut absente ou écrasement par un batch obsolète).

- **Solution** : **journalisez les caractéristiques au moment du serving** (capturez un instantané exact du vecteur de caractéristiques utilisé lors de l'inférence en ligne) et entraînez directement sur ces instantanés dès que le stockage le permet.

### Piège 4 : fuite de cible via des caractéristiques post-clic

Inclure par erreur dans un modèle CTR des caractéristiques qui n'existent *qu'après* un clic (telles que `dwell_time`, `checkout_step` ou `order_status`).

- **Solution** : imposez une revue stricte de schéma séparant les **caractéristiques pré-requête** (autorisées en entrée du modèle) des **étiquettes post-impression** (autorisées uniquement comme cibles ou agrégats d'événements futurs).

## Liste de contrôle avant d'entraîner tout nouveau modèle

- [ ] Les jeux d'entraînement, de validation et de test sont découpés strictement par horodatage.
- [ ] Toutes les statistiques agrégées (CTR, compteurs, moyennes) n'utilisent que des événements antérieurs à l'horodatage de l'impression.
- [ ] Les éléments non visibles sont exclus des exemples négatifs de classement.
- [ ] Le calcul des caractéristiques est identique entre l'entraînement hors ligne et le serving en ligne (ou repose sur des instantanés journalisés).
- [ ] Les ID froids/inconnus et les variables numériques manquantes disposent de valeurs de repli explicites et testées.

## Références

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Yang, J., et al. (2020). [Mixed Negative Sampling for Learning Two-Tower Neural Networks in Recommendations](https://doi.org/10.1145/3366424.3386195). *WWW 2020*.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). *ACM KDD 2014*.
