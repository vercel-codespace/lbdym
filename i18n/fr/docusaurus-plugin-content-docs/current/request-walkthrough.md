---
sidebar_position: 1.5
---

# Comment fonctionne une requête de recommandation ?

Alice ouvre une application de shopping. Un lot de chaussettes arrive **quatrième** au classement par score, mais apparaît en **deuxième** position à l’écran. Pourquoi ?

Imaginez une boutique bien plus grande que celle du [premier exercice](./first-recommendations). Dans cette boutique, Alice n’a consulté que des chaussures de piste, des chaussettes de trail et un article sur l’alimentation pendant un marathon. L’application demande à la boutique de choisir, parmi deux millions de produits, cinq articles qu’Alice n’a pas encore vus. C’est une **requête de recommandation**.

## Comment passer de deux millions de produits à cinq ?

La boutique vise un délai de réponse d’un dixième de seconde (100 millisecondes). Elle commence par repérer des produits prometteurs, les **candidats**, et réserve les calculs les plus coûteux à une petite partie d’entre eux. Les temps de cet exemple sont mesurés depuis l’envoi de la requête.

| Temps écoulé | Étape | Ce que fait le système |
| --- | --- | --- |
| 8 ms | Collecte d’indices | Il consulte les clics et achats récents d’Alice. |
| 28 ms | Recherche de candidats | Il réunit 600 suggestions. Une fois les doublons, les produits déjà vus et les articles épuisés retirés, il reste 420 candidats. |
| 40 ms | Préclassement | Une estimation rapide réduit la liste à 100 produits. Une petite boutique pourrait sauter cette étape. |
| 72 ms | Classement fin | Il estime les probabilités de clic et d’achat pour chacun des 100 produits et les trie par score. |
| 86 ms | Reclassement | Il choisit cinq articles qui se complètent. |
| 95 ms | Réponse | Il envoie la liste ordonnée à l’application. |

<details>
<summary>D’où viennent les 600 suggestions ?</summary>

Le système lance trois recherches en parallèle.

- Le [filtrage collaboratif par article](./fundamentals/collaborative-filtering) repère 200 produits sur lesquels cliquent souvent les personnes qui ont consulté les mêmes articles qu’Alice.
- Un [modèle à deux tours](./deep-learning/two-tower-retrieval) représente les centres d’intérêt d’Alice et chaque produit par des listes de nombres. Une recherche rapide repère 250 correspondances proches.
- La boutique propose 150 articles populaires ou nouveaux, dont un gel énergétique tout juste lancé qui a encore reçu très peu de clics.

Si les chaussettes ne figurent pas parmi les 420 candidats, même le meilleur modèle de classement ne pourra pas les placer en deuxième position. Il ne peut évaluer que les produits qui lui parviennent.

</details>

## Pourquoi les chaussettes arrivent-elles quatrièmes au classement ?

Supposons que la boutique attribue un point par clic et quatre points supplémentaires si le clic aboutit à un achat. Elle donne ainsi plus de poids aux achats. Un **modèle** s’appuie sur les comportements observés lors de visites passées pour estimer la probabilité de chaque action.

Voici les six meilleurs scores. Les deux pourcentages indiquent ce qui pourrait se passer chaque fois que le produit apparaît à l’écran.

| Produit | Marque | Clic | Clic puis achat | Score |
| --- | --- | --- | --- | --- |
| Chaussures Pro | A | 14 % | 3 % | 0,260 |
| Chaussures Lite | A | 13 % | 2,8 % | 0,242 |
| Chaussures de course sur route | A | 12 % | 2,5 % | 0,220 |
| Chaussettes en mérinos | B | 11 % | 2,4 % | **0,206** |
| Montre GPS | C | 9 % | 2,2 % | 0,178 |
| Nouveau gel énergétique | D | 5 % | 1 % | 0,090 |

Pour les chaussettes, on prévoit **0,11 + 4 × 0,024 = 0,206** point en moyenne par affichage. Le score sert à classer les articles. La probabilité d’achat estimée reste de 2,4 %.

<details>
<summary>Quel est le rapport avec les taux CTR et CVR ?</summary>

Imaginons que les chaussettes s’affichent 1 000 fois dans des circonstances similaires. Le modèle prévoit environ 110 clics, dont 24 aboutiront à un achat.

- Le taux de clics prévu (`pCTR`) est de 110 sur 1 000, soit 11 %.
- Le taux de conversion prévu **parmi les clics** (`pCVR`) est de 24 sur 110, soit environ 21,8 %.
- La probabilité estimée d’un clic suivi d’un achat **par affichage** (`pCTCVR`) est de 24 sur 1 000, soit 2,4 %.

On a donc `pCTCVR = pCTR × pCVR`. La boutique utilise la formule `score = pCTR + 4 × pCTCVR`.

</details>

## Pourquoi les chaussettes s’affichent-elles en deuxième position ?

Avec les cinq meilleurs scores, les trois premières places reviendraient à des chaussures de la marque A. Le **reclassement** permet de tenir compte des articles déjà choisis.

1. Pour les trois premières places, on suit l’ordre des scores en sautant les marques déjà retenues. On obtient **chaussures Pro → chaussettes en mérinos → montre GPS**.
2. On réserve la quatrième place à la nouveauté la mieux classée qui correspond aux centres d’intérêt d’Alice. Le **gel énergétique** a un lien avec son article sur la nutrition. Donner sa chance à un produit encore peu connu, c’est ce qu’on appelle l’**exploration**.
3. La dernière place revient au meilleur score restant, celui des **chaussures Lite**. La limite par marque ne concernait que les trois premières places.

Les chaussettes remontent parce que les chaussures Lite et les chaussures de course sur route sont de la même marque que les Pro. Leur score reste de 0,206.

## Que peut apprendre l’application du comportement d’Alice ?

Seuls les trois premiers articles apparaissent à l’écran. Chaque affichage d’un article compte pour une **impression**. Alice clique sur les chaussettes et les achète deux minutes plus tard.

| Produit | Ce que l’application a observé |
| --- | --- |
| Chaussures Pro et montre GPS | Les articles se sont affichés sans recevoir de clic. On ignore pourquoi. |
| Chaussettes en mérinos | Après l’affichage, Alice a cliqué puis acheté les chaussettes. |
| Gel énergétique et chaussures Lite | L’application a reçu ces articles, mais ils ne sont jamais apparus à l’écran. On les exclut du décompte des impressions sans clic. |

Au prochain rafraîchissement, la boutique pourra masquer ces chaussettes grâce à l’historique des achats mis à jour. Plus tard, elle pourra relier les impressions aux clics et aux achats à l’aide des identifiants de requête et de produit. Ces exemples servent à entraîner le modèle pour améliorer ses prévisions lors des prochaines visites.

Pour découvrir comment le système sélectionne les candidats, commencez par le [filtrage collaboratif](./fundamentals/collaborative-filtering). Pour aller plus loin, explorez les [données d’entraînement](./evaluation-and-serving/feature-engineering-and-data), la [recherche rapide](./evaluation-and-serving/serving-architecture-and-ann) ou l’[atelier Python](./practical-tutorials/hands-on-mini-recsys).
