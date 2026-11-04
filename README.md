# TAXI_ML — Répartition intelligente des taxis

Projet de Machine Learning qui vise à prédire **où un taxi libre doit se rendre** pour maximiser ses courses et limiter les trajets à vide et les temps d'attente.

## Problème

Repositionner un taxi inoccupé entre les zones de la ville afin d'augmenter le nombre de prises en charge attendues, tout en limitant les trajets à vide.

## Données

Dataset ouvert : **NYC Taxi Trip Records** (courses de taxis jaunes et verts de New York).

Les fichiers bruts ne sont pas versionnés (voir `.gitignore`) : les télécharger et les placer en local avant d'exécuter le pipeline.

## Formulation

| Élément | Description |
|---|---|
| **État** | Zone actuelle, heure de la journée, demande historique par zone, temps d'attente estimé |
| **Actions** | Rester sur place ou se déplacer vers une zone voisine accessible |
| **Récompense** | Revenu simulé des courses − coûts de repositionnement − coûts d'attente − coûts d'exploitation |

## Plan de travail

1. **Agrégation** : regrouper les courses par créneau horaire et par zone.
2. **Simulateur** : construire un simulateur par zones, avec des hypothèses explicites sur les prises en charge et les temps de trajet.
3. **Politique** : entraîner une politique de repositionnement (apprentissage par renforcement ou méthode équivalente).
4. **Évaluation** : tester sur des dates postérieures à celles d'entraînement, pour éviter toute fuite temporelle.

## Baselines

- **Rester sur place** : le taxi ne bouge jamais.
- **Zone la plus demandée** : le taxi se rend vers la zone ayant le plus de demande historique.

## Questions d'analyse

- Comment la politique change-t-elle pendant les heures de pointe ?
- Quelle est la sensibilité des résultats aux coûts de déplacement ?
- Quels aspects de la demande ne peuvent pas être observés à partir des courses terminées (demande non servie, clients qui renoncent, etc.) ?

## Structure du projet

```
TAXI_ML/
├── README.md
└── .gitignore
```

La structure sera complétée au fil du projet.
