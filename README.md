# MLOps Recommender System

## Description

Ce projet consiste à développer un système de recommandation de films basé sur le dataset MovieLens 1M, en appliquant les principes fondamentaux du MLOps.

Le pipeline permet de préparer les données, d'entraîner un modèle baseline et de suivre les expériences avec MLflow.

## Structure du projet

```text
mlops-recommender/
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
├── models/
├── reports/
├── src/
│   ├── data/
│   │   └── load_data.py
│   ├── features/
│   ├── models/
│   │   └── train.py
│   ├── serving/
│   └── monitoring/
├── tests/
│   ├── unit/
│   └── integration/
├── notebooks/
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies utilisées

- Python
- Pandas et NumPy
- Scikit-learn
- PyYAML
- MLflow
- Git et GitHub

## Installation

Cloner le dépôt :

```bash
git clone https://github.com/Votre_Username/mlops-recommender.git
cd mlops-recommender
```

Créer et activer l'environnement virtuel :

```bash
python -m venv venv
```

Sous Windows :

```powershell
venv\Scripts\activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Dataset

Télécharger le dataset MovieLens 1M depuis :

https://files.grouplens.org/datasets/movielens/ml-1m.zip

Extraire le dossier `ml-1m` dans `data/raw/`.

Le fichier attendu est :

```text
data/raw/ml-1m/ratings.dat
```

## Exécution du pipeline

Préparer les données :

```bash
python src/data/load_data.py
```

Entraîner le modèle :

```bash
python src/models/train.py
```

## Suivi des expériences

Lancer l'interface MLflow :

```bash
mlflow ui
```

Accéder à l'interface :

http://127.0.0.1:5000

L'expérience enregistrée est `recommender-baseline`.

## Résultat

Le modèle baseline obtient un RMSE de **0.1965** sur les données de test, avec les notes normalisées entre 0 et 1.

Le modèle et les métriques sont sauvegardés localement. Les données brutes, les données traitées et les modèles générés ne sont pas versionnés dans Git.


                                                                                            AFRAS Fatima-Ezzahrae
