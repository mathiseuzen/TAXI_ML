# TAXI_ML — Répartition intelligente des taxis

Projet de Machine Learning qui vise à prédire **où un taxi libre doit se rendre** pour maximiser les prises en charge tout en limitant les trajets à vide et les temps d'attente.

## Problème

Repositionner un taxi inoccupé entre les zones de la ville pour augmenter le nombre de prises en charge attendues, en limitant les trajets à vide.

## Données

Jeu de données ouvert : **NYC Taxi Trip Records**, courses des taxis jaunes et verts, fichiers mensuels au format PARQUET, de janvier 2022 à septembre 2026.

Les données ne sont pas versionnées sur GitHub (voir `.gitignore`). Pour les télécharger dans `data/raw/` :

```bash
python scripts/download_data.py
```

Les fichiers déjà téléchargés sont ignorés. Les documents de référence (dictionnaires de données) sont dans `docs/reference/`.

## Formulation

| Élément | Description |
|---|---|
| **État** | Zone actuelle, heure de la journée, demande historique par zone, temps d'attente estimé |
| **Actions** | Rester sur place ou se déplacer vers une zone voisine accessible |
| **Récompense** | Revenu simulé des courses − coût de repositionnement − coût d'attente − coût d'exploitation |

## Plan de travail

1. **Agrégation** : regrouper les courses par créneau horaire et par zone.
2. **Simulateur** : construire un simulateur par zones, avec des hypothèses explicites sur les prises en charge et les temps de trajet.
3. **Politique** : entraîner une politique de repositionnement (apprentissage par renforcement ou méthode équivalente).
4. **Évaluation** : tester sur des dates postérieures à la période d'entraînement, pour éviter toute fuite temporelle.

## Baselines

- **Rester sur place** : le taxi ne bouge jamais.
- **Zone la plus demandée** : le taxi se dirige vers la zone ayant la plus forte demande historique.

## Questions d'analyse

- Comment la politique change-t-elle pendant les heures de pointe ?
- Quelle est la sensibilité des résultats aux coûts de déplacement ?
- Quels aspects de la demande ne peuvent pas être observés à partir des courses terminées (demande non servie, clients qui renoncent, etc.) ?

## Structure du projet

```
TAXI_ML/
├── README.md
├── .gitignore
├── scripts/
│   └── download_data.py
├── docs/
│   └── reference/      # dictionnaires de données (PDF)
└── data/               # non versionné
    └── raw/
```
