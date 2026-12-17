---
sidebar_position: 1.5
---

# Comment fonctionne une requête de recommandation (étape par étape)

Pour rendre le [pipeline multi-étapes](./intro) concret, suivons **une seule requête** depuis l'instant où un utilisateur ouvre l'application jusqu'à l'affichage des éléments classés à l'écran — puis son retour dans le jeu de données d'entraînement.

## Le scénario

- **Utilisatrice** : Alice (`u_42`), une utilisatrice existante qui a récemment cliqué sur des chaussures de course, des chaussettes de trail et un article sur la nutrition pour le marathon.
- **Contexte** : Fil d'accueil de l'application mobile, vendredi à `20:05`, iOS, Wi-Fi.
- **Catalogue** : `2 000 000` d'éléments actifs.
- **Budget de latence** : `100 ms` de bout en bout.

## Chronologie de la requête de bout en bout

```text
t =   0 ms │ Le client envoie GET /recommend?user_id=u_42&scene=home_feed
           ▼
t =   8 ms │ 1. Récupération des caractéristiques (Redis / Online Feature Store)
           │    - Profil utilisateur : age_bucket=25-34, city=Seattle
           │    - Clics temps réel (20 derniers) : [shoe_101, sock_88, gel_19, ...]
           │    - Filtre de Bloom vus/achetés : 450 éléments récemment vus
           ▼
t =  28 ms │ 2. Récupération multi-canaux (en parallèle, 2 M -> 600 candidats)
           │    - Canal A (ItemCF) :          200 éléments similaires aux clics récents
           │    - Canal B (Two-Tower ANN) :   250 éléments via recherche vectorielle HNSW
           │    - Canal C (Tendances/Frais) : 150 éléments populaires + démarrage à froid
           │    - Fusion, déduplication, retrait vus/épuisés -> 420 candidats
           ▼
t =  40 ms │ 3. Pré-classement (modèle léger optionnel, 420 -> 100)
           │    - Produit scalaire rapide / petit MLP éliminant les candidats faibles
           ▼
t =  72 ms │ 4. Classement fin (DeepFM / DIN + multi-tâches, 100 -> 100 scorés)
           │    - Récupération des caractéristiques élément + croisement avec l'historique
           │    - Prédiction de pCTR, pCVR et temps de consultation attendu par élément
           ▼
t =  86 ms │ 5. Reclassement et règles métier (100 -> Top-5 affiché)
           │    - Combinaison des scores multi-tâches -> diversité MMR -> plafond marque/créateur
           │    - Injection d'1 élément frais d'exploration en position n° 4
           ▼
t =  95 ms │ 6. Réponse renvoyée au client + journal d'impression asynchrone vers Kafka
```

## Exemple concret détaillé (au cœur du classement et du reclassement)

Supposons qu'après la récupération et le pré-classement, le modèle de classement fin évalue les meilleurs candidats avec un score d'utilité combiné :

```text
Score = 1.0 · pCTR + 4.0 · pCVR
```

| ID élément | Titre | Catégorie | Marque | pCTR | pCVR | Score brut |
| --- | --- | --- | --- | --- | --- | --- |
| `i_10` | Carbon Trail Runner Pro | Chaussures de course | Marque A | 0,14 | 0,030 | **0,260** |
| `i_11` | Carbon Trail Runner Lite | Chaussures de course | Marque A | 0,13 | 0,028 | **0,242** |
| `i_12` | Road Marathon Shoe X | Chaussures de course | Marque A | 0,12 | 0,025 | **0,220** |
| `i_25` | Merino Trail Socks (lot de 3) | Accessoires | Marque B | 0,11 | 0,024 | **0,206** |
| `i_40` | GPS Running Watch S3 | Objets connectés | Marque C | 0,09 | 0,022 | **0,178** |
| `i_99` | New Electrolyte Gel Pack *(nouveau)* | Nutrition | Marque D | 0,05 | 0,010 | **0,090** |

### Que se passe-t-il SANS reclassement ?

Un tri strict par `Score brut` produit :
`[i_10, i_11, i_12, i_25, i_40]`

- Les positions 1 à 3 affichent **trois chaussures de course quasi identiques de la même marque (Marque A)**.
- Si Alice n'est pas prête à acheter des chaussures à cet instant, tout le premier écran paraît répétitif et gâché.
- Le nouvel élément `i_99` ne reçoit aucune exposition et reste bloqué en démarrage à froid.

### Que se passe-t-il AVEC reclassement ?

En appliquant trois règles simples de reclassement :
1. **Dispersion de marque** : au plus 1 élément par marque dans les 3 premières positions.
2. **Diversité MMR** : pénaliser les éléments appartenant à la même catégorie que ceux déjà sélectionnés.
3. **Exploration démarrage à froid** : réserver la position n° 4 à un élément frais pertinent (`i_99`).

Le Top-5 final servi devient :

| Position | ID élément | Raison du placement |
| --- | --- | --- |
| **1** | `i_10` (Carbon Trail Runner Pro) | Meilleur score combiné (`0,260`) |
| **2** | `i_25` (Merino Trail Socks) | Score élevé (`0,206`) + catégorie et marque différentes (`i_11`, `i_12` différés) |
| **3** | `i_40` (GPS Running Watch S3) | Catégorie complémentaire + forte valeur de conversion |
| **4** | `i_99` (New Electrolyte Gel Pack) | Exploration ciblée de démarrage à froid en lien avec le clic nutrition d'Alice |
| **5** | `i_11` (Carbon Trail Runner Lite) | Solide seconde option de chaussure placée après la fenêtre de diversité |

## Fermer la boucle de rétroaction

La requête ne s'arrête **pas** une fois l'écran affiché :

1. **Journal d'impressions** : le serveur journalise `(request_id, user_id=u_42, shown_items=[i_10, i_25, i_40, i_99, i_11], positions=[1..5], model_version="ranker_v14", features_snapshot)`.
2. **Journal d'actions** : Alice fait défiler `i_10` sans cliquer, clique sur `i_25` (les chaussettes) et l'achète 2 minutes plus tard.
3. **Mise à jour des caractéristiques temps réel (quelques secondes)** : un job de streaming (par ex. Kafka + Flink) ajoute `i_25` à la liste des clics récents d'Alice dans Redis ainsi qu'à son filtre d'achats — ainsi, dès son prochain rafraîchissement, elle cesse immédiatement de voir exactement les mêmes chaussettes et découvre des accessoires complémentaires.
4. **Jointure des données d'entraînement (quelques heures / quotidienne)** : un pipeline hors ligne joint les journaux d'impressions aux journaux de clics/achats via `request_id` afin de construire des lignes d'entraînement étiquetées (`i_25` = clic + achat positif ; `i_10`, `i_40` = impressions négatives) pour le réentraînement du lendemain.

## Points clés à retenir

- **Aucun modèle unique ne fait tout** : la récupération optimise la *vitesse et la couverture*, le classement fin optimise des *probabilités calibrées* et le reclassement optimise *l'expérience utilisateur et les contraintes métier*.
- **L'état circule en boucle** : les journaux de serving d'aujourd'hui deviennent les étiquettes d'entraînement de demain — c'est pourquoi une journalisation propre et une [ingénierie des caractéristiques sans fuite de données](./evaluation-and-serving/feature-engineering-and-data) comptent tout autant que l'architecture du modèle.
- **Étapes suivantes** : approfondissez avec [Ingénierie des caractéristiques et échantillonnage](./evaluation-and-serving/feature-engineering-and-data), [Serving en ligne et recherche ANN](./evaluation-and-serving/serving-architecture-and-ann), ou exécutez une mini version complète de ce pipeline dans [Atelier pratique : mini système de recommandation multi-étapes](./practical-tutorials/hands-on-mini-recsys).
