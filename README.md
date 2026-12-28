# 🏠 Prix des Logements en Californie — Data Mining & Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)](Mini_Projet_California_Housing.ipynb)
[![Status](https://img.shields.io/badge/Validation-5--Fold%20CV%20%7C%20Zero%20Leakage-2E7D32)]()

> **Mini-Projet — Sujet 2 : California Housing**  
> **Module :** Data Mining et Machine Learning  
> **Établissement :** Université Hassan II de Casablanca — Faculté des Sciences et Techniques (FST) de Mohammedia  
> **Filière :** Ingénierie des Données et Systèmes Intelligents (IDSI — 3e année, S5, 2026/2027)  
> **Demandé par :** Pr. Amine EL HOSSI  
> **Réalisé par :** Hamza ADERDOUR & Aymane CHELLAK

---

## 🎯 Problématique & Double Objectif

L'objectif de ce projet est d'analyser le marché immobilier californien à l'échelle des secteurs de recensement (*block groups*) à partir du jeu de données Kaggle **California Housing Prices** (`housing.csv`, **20 640 lignes × 10 colonnes**) et de résoudre conjointement **deux tâches supervisées** complétées par une **segmentation non supervisée** :

1. **Régression :** Prédire la valeur médiane d'un logement (`median_house_value`, en dollars).
2. **Classification binaire :** Identifier si un secteur est considéré comme **« cher »** (`is_expensive = 1` si `median_house_value > 179 500 $`, seuil médian calculé **strictement sur le jeu d'entraînement**).
3. **Clustering (Data Mining non supervisé) :** Découvrir des profils géo-économiques de quartiers par **K-Means** sur `(longitude, latitude, median_income)` sans accès à la cible.

Le choix de la version Kaggle (plutôt que `fetch_california_housing` de Scikit-Learn) permet d'exploiter la variable catégorielle `ocean_proximity` (5 modalités) et de traiter **207 valeurs manquantes** réelles sur `total_bedrooms` (`1,00 %`).

---

## 🏗️ Architecture du Pipeline Anti-Leakage

Pour garantir une évaluation honnête et reproductible (`RANDOM_STATE = 42`), le découpage Train/Test est exécuté **en amont** de toute imputation, transformation ou calcul de seuil :

```mermaid
flowchart LR
    A["housing.csv<br/>20 640 × 10"] --> B["StratifiedShuffleSplit 80/20<br/>sur tranches de median_income"]
    B --> C["Train : 16 512 × 9<br/>Seuil médian = 179 500 $"]
    B --> D["Test : 4 128 × 9<br/>(gelé jusqu'à l'évaluation)"]
    C --> E["ColumnTransformer (fit sur Train)"]
    E --> F["1. Imputation médiane (total_bedrooms)<br/>2. 3 ratios métiers + log1p (8 cols)<br/>3. OneHotEncoder (ocean_proximity)<br/>4. StandardScaler → 16 features, 0 NaN"]
    F --> G["Data Mining & ML<br/>K-Means · 7 Régresseurs · 6 Classifieurs"]
    D --> H["Transform seul → Évaluation finale"]
    G --> H
```

### Variables créées (Feature Engineering)

| Variable dérivée | Formule | Rôle métier |
| :--- | :--- | :--- |
| `rooms_per_household` | `total_rooms / households` | Taille moyenne des logements du secteur |
| `bedrooms_per_room` | `total_bedrooms / total_rooms` | Proportion de chambres (densité résidentielle) |
| `population_per_household` | `population / households` | Nombre moyen d'occupants par foyer |

---

## 🔍 Principaux Enseignements de l'EDA

- **Prédicteur linéaire n°1 :** `median_income` affiche une corrélation de **$r = +0,6881$** avec `median_house_value`, loin devant `total_rooms` (`+0,1342`) et `housing_median_age` (`+0,1056`).
- **Effet littoral marqué :** Les prix se concentrent autour de San Francisco, Los Angeles et San Diego (`<1H OCEAN` : 44,26 %, `NEAR OCEAN` : 12,88 %, `NEAR BAY` : 11,09 %), face aux zones intérieures nettement plus abordables (`INLAND` : 31,74 % ; `ISLAND` : 0,02 %, soit 5 secteurs).
- **Plafonnement artificiel (capping) :** **965 secteurs** (`4,68 %`) sont plafonnés à **500 001 \$** et **1 273 secteurs** (`6,17 %`) atteignent le plafond de **52 ans** sur `housing_median_age`.
- **Équilibre des classes :** Après création de `is_expensive` avec le seuil Train (`179 500 $`), la proportion de secteurs chers est de **49,95 %** en Train et **50,41 %** en Test.

---

## 📊 Résultats Expérimentaux

### 1. Clustering K-Means ($k = 5$) — Analyse a posteriori

Entraîné sur `(longitude, latitude, median_income)` standardisés (Silhouette maximal à $k = 2$ : `0,547` ; $k = 5$ retenu pour la finesse géo-économique) :

| Cluster | Effectif | Revenu médian | Prix médian ($) | Taux de quartiers chers | Profil géo-économique |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Cluster 0** | 468 | 10,11 | 500 001 \$ | **99,1 %** | Enclaves côtières très aisées |
| **Cluster 1** | 2 412 | 5,10 | 263 350 \$ | **80,8 %** | Zones urbaines côtières (Nord / Baie) |
| **Cluster 3** | 3 589 | 5,01 | 241 700 \$ | **79,2 %** | Zones urbaines côtières (Sud) |
| **Cluster 2** | 5 623 | 2,75 | 152 300 \$ | **33,1 %** | Zones périurbaines et intermédiaires |
| **Cluster 4** | 4 420 | 2,78 | 121 400 \$ | **25,6 %** | Zones intérieures et rurales modestes |

### 2. Benchmark Régression (`median_house_value`) — 5-Fold CV & Test

| Rang | Modèle | CV RMSE ($) | Test RMSE ($) | Test MAE ($) | Test $R^2$ | Temps |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Random Forest** (`n_estimators=200, min_samples_leaf=2`) | 50 526,76 | **47 975,88** | **31 673,29** | **0,8234** | 118,63 s |
| 🥈 | **SVM — SVR (RBF)** (`C=200000, gamma='scale'`) | 55 042,22 | 52 785,78 | 35 631,24 | 0,7862 | 84,05 s |
| 🥉 | **Réseau de neurones (MLP)** (`(64, 32), ReLU, Early Stopping`) | 58 667,19 | 57 206,92 | 40 139,95 | 0,7489 | 40,88 s |
| 4 | **Arbre de décision** (`max_depth=8`) | 62 912,09 | 61 674,69 | 42 537,43 | 0,7081 | 0,82 s |
| 5 | **Lasso** (`alpha=100`) | 68 646,68 | 67 974,81 | 50 868,01 | 0,6455 | 3,35 s |
| 6 | **Ridge** (`alpha=10`) | 68 795,17 | 67 978,10 | 50 826,73 | 0,6454 | 0,05 s |
| 7 | **Régression Linéaire** | 68 167,16 | 68 001,09 | 50 538,22 | 0,6452 | 1,69 s |

> **Constat :** Les modèles linéaires plafonnent autour de **68 000 \$** de RMSE ($R^2 \approx 0,645$). **Random Forest** réduit la RMSE de **29,4 %** par rapport à la baseline linéaire grâce à sa capacité à modéliser les interactions spatiales non linéaires.

### 3. Benchmark Classification (`is_expensive`) — 5-Fold Stratified CV & Test

| Rang | Modèle | CV AUC | Accuracy | F1-Score | Test ROC-AUC | Temps |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Random Forest (Clf)** | 0,9613 | **0,8975** | **0,8984** | **0,9620** | 28,94 s |
| 🥈 | **Réseau de neurones (MLP)** | 0,9515 | 0,8772 | 0,8797 | 0,9519 | 10,48 s |
| 🥉 | **SVM — SVC (RBF)** (`C=1.0, gamma=0.05`) | 0,9400 | 0,8643 | 0,8655 | 0,9432 | 88,18 s |
| 4 | **Régression Logistique** | 0,9246 | 0,8493 | 0,8520 | 0,9251 | 0,32 s |
| 5 | **Arbre de décision** (`max_depth=8`) | 0,9194 | 0,8563 | 0,8584 | 0,9207 | 0,76 s |
| 6 | **Naïf Bayésien (GaussianNB)** | 0,8801 | 0,5506 | 0,1966 | 0,8851 | 0,17 s |

> **Matrice de confusion Random Forest (Test = 4 128 secteurs) :** `1 834` Vrais Négatifs, `213` Faux Positifs, `210` Faux Négatifs, `1 871` Vrais Positifs — erreurs parfaitement équilibrées.  
> **Note sur GaussianNB :** Un ROC-AUC solide (`0,8851`) mais un F1 faible (`0,1966`) au seuil `0,50`, dû à une dérive de calibration provoquée par la corrélation entre variables et la modalité rare `ISLAND` (5 occurrences).

---

## 📁 Structure du Dépôt

```text
.
├── Mini_Projet_California_Housing.ipynb                     # Notebook complet exécuté (37 cellules, 14 graphiques)
├── Rapport_California_Housing_ADERDOUR_CHELLAK.pdf          # Rapport académique complet (12 pages)
├── Presentation_California_Housing_ADERDOUR_CHELLAK.pptx    # Présentation de soutenance (10 slides + notes 5 min)
├── requirements.txt                                         # Dépendances Python
├── .gitignore                                               # Fichiers ignorés par Git
└── README.md                                                # Documentation complète du projet
```

---

## 🚀 Reproduire le Projet

### Option 1 — Google Colab (recommandé)
1. Ouvrez `Mini_Projet_California_Housing.ipynb` dans Google Colab.
2. Exécutez l'ensemble des cellules (`Exécution → Tout exécuter`) — le dataset Kaggle est chargé automatiquement dans le notebook avec `RANDOM_STATE = 42`.

### Option 2 — En local
```bash
git clone https://github.com/HamzaAderdour/california-housing-ml.git
cd california-housing-ml
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Mini_Projet_California_Housing.ipynb
```

---

## 🔭 Pistes d'Amélioration

- **Gradient Boosting :** Évaluer **XGBoost**, **LightGBM** ou **CatBoost** avec optimisation bayésienne des hyperparamètres.
- **Traitement du capping à 500 001 \$ :** Modéliser séparément les 965 secteurs plafonnés (régression censurée / modèle Tobit ou classifieur dédié).
- **Enrichissement géographique :** Intégrer les distances aux pôles d'emploi, la qualité des écoles, les transports et les taux d'intérêt.
- **Explicabilité locale :** Déployer **SHAP** pour justifier chaque estimation individuellement à l'échelle d'un quartier.

---

## 👥 Auteurs & Encadrement

- **Réalisé par :** [Hamza ADERDOUR](https://github.com/HamzaAderdour) & Aymane CHELLAK (IDSI 3e année — FST Mohammedia)
- **Encadré par :** Pr. Amine EL HOSSI — Module *Data Mining et Machine Learning*
