# TAXI_ML — Répartition intelligente des taxis

Projet de Machine Learning qui vise à prédire **où un taxi libre doit se rendre** pour maximiser les prises en charge tout en limitant les trajets à vide et les temps d'attente.

## Problème

Repositionner un taxi inoccupé entre les zones de la ville pour augmenter le nombre de prises en charge attendues, en limitant les trajets à vide.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Données

Jeu de données ouvert : **NYC Taxi Trip Records**, courses des taxis jaunes et verts, fichiers mensuels au format PARQUET, de janvier 2022 à septembre 2026.

Les données ne sont pas versionnées sur GitHub (voir `.gitignore`). Pour les télécharger dans `data/raw/` :

```bash
python scripts/download_data.py
```

Les fichiers déjà téléchargés sont ignorés.

**Taxis jaunes et verts :** les jaunes (licence « medallion ») peuvent prendre des passagers partout dans la ville. Les verts, apparus en 2013, ne peuvent prendre des passagers en maraude que dans les arrondissements hors Manhattan et au nord de Manhattan (au-dessus de W 110 St / E 96 St). Leurs fichiers ont un champ `trip_type` en plus.

**Documents de référence** (dans `docs/reference/`) :
- `trip_record_user_guide.pdf` : présentation du TLC, historique et méthode de téléchargement des données.
- `data_dictionary_trip_records_yellow.pdf` : description des colonnes des fichiers jaunes.
- `data_dictionary_trip_records_green.pdf` : description des colonnes des fichiers verts.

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
├── requirements.txt
├── scripts/
│   └── download_data.py
├── docs/
│   └── reference/      # guide utilisateur et dictionnaires de données (PDF)
└── data/               # non versionné
    └── raw/
```
