
# Analyse des résultats — Phase 1

## Protocole expérimental

- Dataset composé de 6 325 classes Java issues de 17 versions de projets PROMISE.
- Trois catégories de sévérité : HEALTHY (0 bug), SLIGHTLY_DEFECTED (1 à 2 bugs) et SERIOUSLY_DEFECTED (plus de 2 bugs).
- Utilisation d'une régression logistique avec la stratégie One-vs-Rest.
- Validation croisée stratifiée à 10 plis, avec `shuffle=True` et `random_state=42`.
- Les mêmes partitions sont utilisées pour les quatre configurations.
- Le modèle utilise `LogisticRegression(solver="lbfgs", max_iter=5000, C=1.0)`, sans pondération des classes.
- Les valeurs manquantes sont remplacées par la médiane et les données sont normalisées avec `StandardScaler`. Ces opérations sont réalisées à l'intérieur du pipeline, uniquement sur les données d'entraînement de chaque pli.
- La variable `bug_count` est utilisée pour définir les catégories, mais elle n'est pas utilisée comme variable d'entrée du modèle.
- Les intervalles de confiance à 95 % sont calculés par bootstrap percentile sur les scores des 10 plis, avec 1 000 répétitions.

## Résultats

| Configuration | AUC-OVR moyenne | F1 macro moyen | Accuracy moyenne |
|---|---:|---:|---:|
| Basic — 20 métriques classiques | 0.7286 | 0.4469 | 0.6225 |
| New — 10 nouvelles métriques | 0.7197 | 0.4028 | 0.6111 |
| Selected — 20 classiques + 6 nouvelles | 0.7501 | 0.4825 | 0.6375 |
| Full — 30 métriques | 0.7503 | 0.4842 | 0.6379 |

Les moyennes, les écarts-types et les intervalles de confiance détaillés sont disponibles dans `performance_summary.csv`.

## Interprétation

La configuration New obtient des résultats inférieurs à ceux de Basic, notamment pour le F1 macro. Les dix nouvelles métriques utilisées seules ne donnent donc pas de meilleurs résultats que les vingt métriques classiques.

L'ajout de six nouvelles métriques à la configuration Basic améliore les trois scores. La configuration Selected atteint une AUC-OVR de 0.7501 et un F1 macro de 0.4825.

La configuration Full obtient les meilleurs scores moyens, avec une AUC-OVR de 0.7503 et un F1 macro de 0.4842. Cependant, la différence avec Selected est très faible. Les résultats ne montrent pas de différence importante entre ces deux configurations.

Le F1 macro est particulièrement utile dans cette expérience, car les trois catégories ne contiennent pas le même nombre de classes.

## Répartition des classes et limites du modèle

La répartition des classes dans le dataset est la suivante :

- HEALTHY : 3 693 classes (58,4 %).
- SLIGHTLY_DEFECTED : 2 089 classes (33,0 %).
- SERIOUSLY_DEFECTED : 543 classes (8,6 %).

Cette différence entre les effectifs peut influencer les performances du modèle.

Pour la configuration Full, la matrice de confusion montre que 109 classes sur 543 de la catégorie SERIOUSLY_DEFECTED sont correctement reconnues, soit un rappel d'environ 20,1 %.

Le modèle reconnaît donc mieux les classes HEALTHY que les classes les plus sévèrement affectées. Malgré les bons résultats globaux, la détection des classes SERIOUSLY_DEFECTED reste une difficulté importante.

## Tests statistiques

### Test de Mann–Whitney U

Le test de Mann–Whitney U est appliqué séparément à chaque classe selon la stratégie One-vs-Rest.

Pour chaque classe, les probabilités prédites sont comparées entre deux groupes : les observations appartenant réellement à cette classe et les observations appartenant aux deux autres classes.

L'hypothèse testée est que les probabilités sont plus élevées pour les observations appartenant réellement à la classe étudiée.

Les trois p-values obtenues pour chaque configuration sont corrigées avec la méthode de Holm. Ce test permet d'évaluer la capacité du modèle à distinguer chaque classe, mais ne compare pas directement les configurations entre elles.

### Test de Wilcoxon signé-rang

Le test de Wilcoxon est utilisé pour comparer les scores AUC-OVR et F1 macro de chaque configuration avec ceux de Basic.

La comparaison est effectuée sur les dix plis de validation croisée. Les mêmes partitions étant utilisées pour toutes les configurations, les comparaisons sont appariées.

Les p-values sont corrigées avec la méthode de Holm, séparément pour l'AUC-OVR et le F1 macro.

Ces résultats doivent être interprétés avec prudence, car les scores des plis d'une validation croisée ne sont pas totalement indépendants.

## Comparaison avec le mémoire

Les résultats de cette expérience sont comparés aux valeurs présentées dans le mémoire précédent. Les valeurs de référence et les écarts sont disponibles dans `comparison_with_memoire.csv`.

Les résultats obtenus sont proches de ceux du mémoire, mais ils ne sont pas identiques. Ces différences peuvent être liées aux paramètres du modèle, à la graine utilisée, au découpage des données ou au prétraitement.
