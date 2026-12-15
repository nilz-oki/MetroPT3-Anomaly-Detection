# Détection d'anomalies dans un système de compression ferroviaire par Machine Learning

Projet académique de groupe réalisé à partir du jeu de données **MetroPT-3**, qui contient des mesures de capteurs provenant du compresseur d'air d'un train de métro.

L'objectif est d'identifier des comportements inhabituels dans les données des capteurs à l'aide de méthodes de détection d'anomalies **non supervisées**, puis de comparer trois algorithmes : Isolation Forest, Local Outlier Factor (LOF) et One-Class SVM.

> **Important :** une anomalie détectée correspond à un comportement inhabituel par rapport à la période de référence. Elle ne constitue pas, à elle seule, la preuve d'une panne.

## Contenu du dépôt

```text
MetroPT3-Anomaly-Detection/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── MetroPT3_Anomaly_Detection.ipynb
    └── metropt+3+dataset/              # à créer localement, non versionné
        └── MetroPT3(AirCompressor).csv
```

Le fichier CSV du dataset n'est pas inclus dans ce dépôt. Il doit être téléchargé séparément depuis la source officielle UCI (voir la section **Jeu de données**).

## Jeu de données

Le projet utilise **MetroPT-3 Dataset**, un jeu de données de séries temporelles multivariées contenant **1 516 948 observations** et **15 signaux de capteurs** analogiques et numériques associés au compresseur d'air d'un train de métro.

- Source officielle : [UCI Machine Learning Repository — MetroPT-3 Dataset](https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset)
- DOI : [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R)
- Créateurs : Narjes Davari, Bruno Veloso, Rita Ribeiro et João Gama.
- Licence du dataset : **Creative Commons Attribution 4.0 International (CC BY 4.0)**.

Après téléchargement, placez le fichier `MetroPT3(AirCompressor).csv` dans le dossier `metropt+3+dataset`, à côté du notebook :

```text
notebooks/metropt+3+dataset/MetroPT3(AirCompressor).csv
```

Le chemin relatif `metropt+3+dataset/MetroPT3(AirCompressor).csv` doit être conservé tel quel, car il est défini dans le notebook par la variable `DATA_PATH`.

## Méthodologie

### 1. Préparation et exploration des données

- Chargement des données et conversion de la colonne temporelle.
- Vérification de la qualité des données, des intervalles entre mesures, des périodes manquantes et des redondances entre capteurs.
- Regroupement des mesures dans des fenêtres temporelles de **5 minutes**, sans chevauchement.
- Extraction de **36 variables** : pour les 7 capteurs analogiques, calcul de la moyenne, de l'écart-type, du minimum et du maximum ; pour les 8 capteurs numériques, calcul de la moyenne.
- Suppression des fenêtres vides ou contenant encore des valeurs manquantes après le traitement.

Le jeu préparé contient **50 772 fenêtres** et 36 variables.

### 2. Découpage chronologique et standardisation

Le découpage respecte l'ordre du temps afin d'éviter d'utiliser les données futures pour entraîner les modèles :

| Ensemble | Période / règle | Nombre de fenêtres |
|---|---|---:|
| Entraînement | 80 % des fenêtres de février 2020 | 5 704 |
| Calibration | 20 % restants de février 2020 | 1 426 |
| Évaluation | Mars à septembre 2020 | 43 642 |

Le `StandardScaler` est ajusté uniquement sur les données d'entraînement. Le même scaler est ensuite appliqué aux ensembles de calibration et d'évaluation.

### 3. Modèles étudiés

Les trois modèles utilisent les mêmes variables, le même découpage chronologique et la même méthode de calibration des seuils.

| Algorithme | Principe | Contribution indiquée dans le notebook |
|---|---|---|
| Isolation Forest | Isole les observations atypiques à l'aide d'arbres aléatoires. | **ABOUFARID Mohammed Taha** |
| Local Outlier Factor (LOF) | Compare la densité locale d'une observation à celle de ses voisins. | **MSSYAH NAWFAL** |
| One-Class SVM | Apprend une frontière autour des observations de référence, avec un noyau RBF. | **LAHMAR NIZAR** |

### 4. Calibration et comparaison

Pour chaque modèle, les seuils sont calculés à partir des quantiles bas des scores obtenus sur l'ensemble de calibration : **0,5 %, 1 % et 2 %**. Les modèles sont ensuite appliqués à l'ensemble d'évaluation.

La comparaison porte notamment sur :

- le taux de fenêtres détectées comme anormales ;
- la couverture des quatre événements de fuite d'air documentés dans le dataset ;
- le nombre et la durée des épisodes d'anomalies ;
- la variation des résultats selon les mois et les seuils ;
- l'accord entre les modèles et leurs temps d'exécution.

## Résultats principaux

Part des fenêtres de l'ensemble d'évaluation signalées comme anormales, selon le seuil de calibration :

| Modèle | Seuil 0,5 % | Seuil 1 % | Seuil 2 % |
|---|---:|---:|---:|
| Isolation Forest | 10,68 % | 13,31 % | 18,05 % |
| One-Class SVM | 21,41 % | 26,98 % | 45,78 % |
| LOF | 59,19 % | 71,91 % | 76,05 % |

Ces valeurs décrivent les résultats de cette expérience et ne constituent pas une mesure de précision globale. Le dataset ne possède pas une vérité terrain complète : seuls quatre événements de fuite d'air sont documentés. Il n'est donc pas possible de calculer de manière fiable une précision, un rappel, une exactitude ou un F1-score globaux à partir de ces annotations incomplètes.

Les modèles signalent des proportions très différentes de fenêtres. Un taux de détection plus faible ne signifie pas automatiquement qu'un modèle est meilleur ; les résultats doivent être interprétés avec les limites du dataset et de la période de référence.

## Installation et exécution

### Prérequis

- Python 3.
- Le fichier CSV MetroPT-3 téléchargé depuis la source UCI.

### 1. Cloner ou télécharger le dépôt

Après avoir récupéré le dépôt, ouvrez un terminal dans son dossier principal.

### 2. Créer un environnement virtuel (recommandé)

Sous Windows :

```bash
py -m venv .venv
.venv\Scripts\activate
```

Sous macOS ou Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Ajouter le dataset

Téléchargez `MetroPT3(AirCompressor).csv` depuis la [page officielle du dataset UCI](https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset), puis placez-le dans :

```text
notebooks/metropt+3+dataset/MetroPT3(AirCompressor).csv
```

### 5. Ouvrir le notebook

Depuis le dossier principal du projet :

```bash
jupyter notebook
```

Ouvrez ensuite `notebooks/MetroPT3_Anomaly_Detection.ipynb` et exécutez les cellules dans l'ordre.

## Limites de l'étude

- Février est utilisé comme période de référence, mais ne représente pas nécessairement un fonctionnement normal garanti.
- Les événements documentés sont peu nombreux et leurs dates peuvent être approximatives ; la documentation comporte aussi des données manquantes pour l'un des événements.
- Une partie des différences détectées après février peut être liée à l'évolution des capteurs ou des conditions de fonctionnement, et pas nécessairement à une panne.
- Les seuils et les hyperparamètres choisis n'ont pas fait l'objet d'une recherche exhaustive.
- Les fenêtres détectées en dehors des événements documentés ne peuvent pas être considérées automatiquement comme des faux positifs ou comme des pannes confirmées.

## Auteurs et contributions

Projet académique de groupe :

- **ABOUFARID Mohammed Taha** — Isolation Forest.
- **MSSYAH NAWFAL** — Local Outlier Factor (LOF).
- **LAHMAR NIZAR** — One-Class SVM.

## Référence et licence du dataset

Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R).

Le dataset est distribué sous licence **CC BY 4.0**. Cette licence concerne le dataset et ne définit pas automatiquement la licence du code ou du notebook de ce projet.
