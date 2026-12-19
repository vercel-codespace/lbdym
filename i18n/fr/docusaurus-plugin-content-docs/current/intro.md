---
sidebar_position: 1
slug: /intro
sidebar_label: Commencez ici
---

# Qu’est-ce qu’un système de recommandation ?

Alice ouvre l’application d’un magasin de sport. Elle n’a encore rien saisi dans la barre de recherche et la première rangée lui propose déjà une montre GPS. Comment la montre est-elle arrivée là ?

Un **système de recommandation** (ou **RecSys**) choisit quoi proposer et dans quel ordre. Une application de musique le fait quand elle choisit le prochain morceau. Une boutique le fait quand elle remplit les deux emplacements sous « Vous aimerez peut-être ».

Vous pouvez [choisir vous-même deux articles pour Alice](./first-recommendations). Il suffit de savoir additionner.

## Que sait la boutique ?

Dans un système de recommandation, la personne qui reçoit les suggestions est l’**utilisateur**. Chacune des choses que la boutique peut lui proposer est un **article**. L’ensemble des articles forme le **catalogue**.

Alice a cliqué sur des chaussures de course Pro et sur des chaussettes de trail. Chaque clic est une **interaction** entre un utilisateur et un article. Que peut-on en déduire ?

| Ce qui s’est passé | Ce que la boutique peut en déduire |
| --- | --- |
| Alice a donné cinq étoiles aux chaussettes. | Elle a exprimé directement une préférence. C’est un **retour explicite**. |
| Alice a cliqué sur les chaussures. | Elles lui plaisent peut-être, ou elle voulait simplement vérifier le prix. C’est un **retour implicite**. |
| Alice n’a jamais cliqué sur la montre. | L’a-t-elle seulement vue ? L’absence de clic, à elle seule, nous apprend peu de choses. |

La situation compte aussi. Alice cherche peut-être un cadeau aujourd’hui. Une recommandation tente de deviner ce qui lui serait utile **en ce moment**.

## Pourquoi une montre ?

Imaginons trois façons de remplir les deux mêmes emplacements.

| Règle | Suggestion possible | Motif |
| --- | --- | --- |
| Montrer les articles populaires | Un tapis de yoga | Beaucoup de clients ont cliqué dessus cette semaine. |
| Comparer les caractéristiques des articles | Des chaussures Lite | Elles appartiennent à la même catégorie que les Pro sur lesquelles Alice a cliqué. |
| Repérer des goûts communs | Une montre GPS | D’autres clients qui ont cliqué sur les mêmes chaussures et chaussettes ont aussi cliqué sur la montre. |

La première règle donne les mêmes suggestions à tout le monde. C’est une bonne **méthode de référence**, une approche simple à laquelle comparer les autres. Elle fonctionne aussi quand on ne sait rien d’un nouveau visiteur, une difficulté appelée [démarrage à froid](./evaluation-and-serving/cold-start-and-reranking).

Les deux autres règles **personnalisent** la liste pour Alice. Comparer les caractéristiques des articles s’appelle le [filtrage basé sur le contenu](./fundamentals/content-based). Repérer des habitudes communes dans les actions des utilisateurs s’appelle le [filtrage collaboratif](./fundamentals/collaborative-filtering). La boutique peut combiner les deux.

## Comment la boutique décide-t-elle quoi afficher ?

1. La **recherche de candidats** rassemble une courte liste de possibilités, les **candidats**. Les clics en commun permettent à la montre d’y figurer.
2. Le **classement** attribue un score à chaque candidat et place les meilleurs scores en tête. L’objectif de la boutique compte. Un article sur lequel on clique par curiosité pourrait descendre dans le classement si l’objectif est de vendre.
3. Le **reclassement** tient compte de toute la liste. Si deux paires de chaussures presque identiques occupaient les deux premières places, la boutique pourrait remplacer l’une d’elles par la montre pour offrir plus de choix.

Une fois la liste affichée, les actions d’Alice peuvent guider les prochaines suggestions. Il y a un piège. Si la boutique montre toujours des chaussures, Alice aura bien plus d’occasions de cliquer sur des chaussures que sur des montres. La boutique risque alors de croire de plus en plus à une préférence qu’elle n’a jamais vraiment vérifiée.

## Pour continuer

1. [Faites vos premières recommandations](./first-recommendations) en comptant les clics. Changez une règle et observez quel article arrive deuxième.
2. [Suivez une requête dans une boutique plus grande](./request-walkthrough) pour voir comment on passe de deux millions de produits à cinq.
3. [Vérifiez les résultats](./evaluation-and-serving/evaluation-metrics) à l’aide des clics d’Alice la semaine suivante.

Si vous connaissez un peu Python, essayez l’[atelier pratique](./practical-tutorials/hands-on-mini-recsys). Le [glossaire](./glossary) vous aidera à comprendre les termes inconnus.

<details>
<summary>Explorer les guides techniques</summary>

- **Apprendre des interactions passées** · [Factorisation matricielle](./fundamentals/matrix-factorization), [recherche à deux tours](./deep-learning/two-tower-retrieval), [prédiction des clics](./deep-learning/ctr-ranking) et [recommandation séquentielle](./deep-learning/sequential-recommendation)
- **Exploiter un service** · [Données d’entraînement](./evaluation-and-serving/feature-engineering-and-data), [recherche rapide](./evaluation-and-serving/serving-architecture-and-ann), [biais et dépannage](./evaluation-and-serving/debugging-and-biases)
- **Construire un système** · [Guide de mise en œuvre](./practical-tutorials/end-to-end-implementation), [commerce en ligne](./practical-tutorials/ecommerce-recommendation), [vidéos courtes](./practical-tutorials/short-video-feed), [actualités et réseaux sociaux](./practical-tutorials/news-and-social-feed)
- **Pour aller plus loin** · [Articles, livres et jeux de données](./references)

</details>
