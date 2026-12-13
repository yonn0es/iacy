# Sentinel-XDR — Détection intelligente des intrusions réseau

## 1. Présentation du projet

Sentinel-XDR est un prototype académique de détection intelligente des intrusions réseau, basé sur des techniques de Machine Learning, de Deep Learning et d'intelligence artificielle explicable (XAI).

Le système analyse des flux réseau issus du dataset UNSW-NB15 afin de distinguer le trafic normal des différentes familles d'attaques.

### Objectifs

- Détecter et classifier les intrusions réseau.
- Comparer plusieurs algorithmes d'apprentissage automatique.
- Réduire les fausses alertes.
- Améliorer la fiabilité des probabilités prédites.
- Expliquer les décisions des modèles avec SHAP.
- Proposer un dashboard interactif destiné à l'analyse de sécurité.

## 2. Architecture globale

```mermaid
graph TD
    A[Dataset UNSW-NB15] --> B[Préparation des données]
    B --> C[Random Forest]
    B --> D[MLP]
    C --> E[Calibration]
    D --> E
    C --> F[FastAPI]
    D --> F
    E --> F
    F --> G[Dashboard Streamlit]
    G --> H[Analyse réseau]
    G --> I[Alertes de sécurité]
    G --> J[Explicabilité SHAP]
    G --> K[Performances]
```

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.13 | Développement |
| Pandas et NumPy | Manipulation des données |
| Scikit-learn | Machine Learning et Deep Learning |
| SHAP | Explicabilité des prédictions |
| Joblib | Sauvegarde des modèles |
| FastAPI | API de prédiction |
| Uvicorn | Serveur API |
| Streamlit | Interface utilisateur |
| Plotly et Matplotlib | Visualisation des résultats |
| Git et GitHub | Gestion des versions |

## 4. Dataset UNSW-NB15

Le projet utilise six classes :

- Normal
- Generic
- Exploits
- Fuzzers
- DoS
- Reconnaissance

Après nettoyage et suppression des doublons :

| Dataset | Nombre de flux |
|---|---:|
| Entraînement | 103 393 |
| Test | 53 813 |

Les modèles utilisent 42 caractéristiques réseau, dont trois variables catégorielles : `proto`, `service` et `state`.

Les colonnes `attack_cat` et `label` sont exclues des variables d'entrée afin d'éviter les fuites de données.

## 5. Sprints 1 à 4 — Préparation et Machine Learning

Les quatre premiers sprints couvrent :

- La sélection des familles d'attaques.
- L'audit et le nettoyage du dataset.
- La création d'une baseline avec la régression logistique.
- L'expérimentation avec Random Forest et Isolation Forest.

La documentation détaillée de ces étapes est disponible dans [README_DARIJA.md](README_DARIJA.md).

## 6. Sprint 5 — Deep Learning

### Objectif

Développer un modèle de Deep Learning capable de classifier les six catégories de trafic réseau et comparer ses performances avec Random Forest.

### Modèle MLP

Le modèle Multi-Layer Perceptron utilise trois couches cachées :

- 128 neurones.
- 64 neurones.
- 32 neurones.

### Méthodologie

- Encodage One-Hot des variables catégorielles.
- Standardisation des variables numériques.
- Séparation stratifiée des données d'entraînement et de validation.
- Pondération des exemples pour prendre en compte le déséquilibre des classes.
- Early stopping pour limiter le surapprentissage.
- Évaluation sur le dataset de test.
- Sauvegarde du pipeline complet avec Joblib.

Fichier principal : `etape_05_deep_learning.py`.

## 7. Sprint 6 — Explicabilité et calibration

### Explicabilité SHAP

SHAP permet d'identifier les caractéristiques qui influencent les décisions des modèles.

Deux niveaux d'explication sont étudiés :

- Explicabilité globale : identification des caractéristiques les plus importantes.
- Explicabilité locale : justification d'une prédiction individuelle.

Les analyses locales couvrent notamment les vrais positifs, faux positifs, vrais négatifs, faux négatifs et confusions entre familles.

### Calibration des probabilités

La calibration isotone est appliquée aux modèles Random Forest et MLP afin d'améliorer la fiabilité de leurs probabilités.

Les indicateurs étudiés comprennent :

- Expected Calibration Error (ECE).
- Brier Score.
- Log Loss.
- Courbes de fiabilité.
- Accuracy et Macro-F1.
- False Positive Rate (FPR).
- False Negative Rate (FNR).

### Configurations finales

| Configuration | Fichier |
|---|---|
| Random Forest initial | `random_forest_final_pipeline.joblib` |
| Random Forest calibré | `random_forest_calibration_finale.joblib` |
| MLP initial | `mlp_final_pipeline.joblib` |
| MLP calibré | `mlp_calibration_finale.joblib` |

Fichier principal : `etape_06_explicabilite_calibration.py`.

## 8. Résultats expérimentaux

| Modèle | Accuracy | Macro-F1 | FPR | FNR | ECE |
|---|---:|---:|---:|---:|---:|
| Random Forest | 70,72 % | 0,680 | 34,39 % | 1,36 % | 9,43 % |
| Random Forest calibré | 74,82 % | 0,679 | 25,04 % | 6,47 % | 5,30 % |
| MLP | 68,94 % | 0,624 | 32,51 % | 2,05 % | 11,50 % |
| MLP calibré | 72,48 % | 0,613 | 26,00 % | 4,51 % | 6,83 % |

### Interprétation

Random Forest calibré obtient la meilleure accuracy et le taux de fausses alertes le plus faible parmi les quatre configurations.

La calibration améliore la fiabilité des probabilités et réduit les fausses alertes. Cependant, elle augmente également le taux d'attaques manquées.

Le choix du modèle doit donc tenir compte du compromis entre détection des intrusions, fausses alertes et fiabilité des prédictions.

Ces résultats sont expérimentaux. Le jeu de test ayant déjà été consulté pendant le développement, une évaluation indépendante supplémentaire serait nécessaire pour confirmer la généralisation des performances.

## 9. Sprint 7 — Intégration de l'application

### Backend FastAPI

Le backend charge les quatre configurations entraînées et expose les fonctionnalités de prédiction à travers une API REST.

| Méthode | Endpoint | Fonction |
|---|---|---|
| GET | `/health` | Vérification de l'état de l'API |
| GET | `/models` | Liste des modèles disponibles |
| GET | `/schema` | Schéma des caractéristiques attendues |
| POST | `/predict` | Prédiction individuelle |
| POST | `/predict/batch` | Prédiction par lot |

### Frontend Streamlit

Le dashboard comporte six pages :

1. Vue globale.
2. Analyse réseau.
3. Menaces détectées.
4. Explicabilité SHAP.
5. Performances.
6. Schéma des données.

### Améliorations fonctionnelles

#### Modernisation du dashboard

- Interface inspirée des dashboards SOC.
- Thème sombre et graphiques interactifs.
- Indicateurs de performance et tableaux filtrables.

#### Gestion des sessions

- Synchronisation des résultats entre les pages.
- Identification du modèle et de la source analysée.
- Réinitialisation des résultats lors d'une nouvelle analyse.
- Séparation des résultats historiques et courants.

#### Échantillonnage

Quatre modes de sélection sont disponibles :

- Séquentiel.
- Aléatoire.
- Stratifié, lorsque les classes réelles sont disponibles.
- Fichier complet.

#### Traitement par lots

Les fichiers volumineux sont divisés en lots de 5 000 flux maximum par requête.

Les résultats sont regroupés automatiquement en conservant des indices uniques. Une barre de progression permet de suivre le traitement.

#### Gestion des alertes

- Affichage des probabilités en pourcentage.
- Distinction des vrais et faux positifs.
- Identification des confusions entre familles d'attaques.
- Identification des alertes non vérifiées lorsque les classes réelles sont absentes.
- Exportation des résultats au format CSV.

#### SHAP dynamique

L'utilisateur peut sélectionner un flux de l'analyse courante et générer une explication locale à la demande.

Cette fonctionnalité utilise Kernel SHAP sur les caractéristiques originales et prend en compte le pipeline de prédiction, y compris la calibration.

Les explications sont approximatives et leur temps de calcul dépend du modèle sélectionné.

#### Évaluation dynamique

Lorsque les classes réelles sont disponibles, le dashboard calcule :

- Accuracy.
- FPR.
- FNR.
- Matrice de confusion.

## 10. Structure du projet

```text
iacy/
├── data/
├── modeles/
├── resultats/
├── experiences/
├── assets/
├── .streamlit/
├── etape_01_choisir_classes.py
├── etape_02_auditer_dataset.py
├── etape_03_baseline.py
├── etape_04_modeles_ml.py
├── etape_05_deep_learning.py
├── etape_06_explicabilite_calibration.py
├── api.py
├── dashboard.py
├── analyse_lots.py
├── shap_dynamic.py
├── test_api.py
├── test_v5.py
├── requirements.txt
├── .gitignore
├── README_DARIJA.md
└── README.md
```

## 11. Installation

### Prérequis

- Python 3.13.
- Git.
- PowerShell sous Windows.

### Cloner le repository

```powershell
git clone -b dev-oumaima https://github.com/yonn0es/iacy.git
cd iacy
```

### Créer un environnement virtuel

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Installer les dépendances

```powershell
python -m pip install -r requirements.txt
```

### Vérifier les données et les modèles

Les fichiers suivants doivent être disponibles :

```text
data/entrainement_6_classes.csv
data/examen_6_classes.csv
modeles/random_forest_final_pipeline.joblib
modeles/random_forest_calibration_finale.joblib
modeles/mlp_final_pipeline.joblib
modeles/mlp_calibration_finale.joblib
```

Si les fichiers nettoyés sont absents, exécuter l'étape 2 après avoir placé les fichiers UNSW-NB15 originaux dans `data/`.

Si les modèles sont absents, exécuter les étapes 5 et 6 pour les régénérer, en respectant les dépendances et les paramètres d'entraînement.

## 12. Lancement de l'application

Deux terminaux sont nécessaires.

### Terminal 1 — Backend FastAPI

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

API : http://127.0.0.1:8000

Documentation Swagger : http://127.0.0.1:8000/docs

### Terminal 2 — Dashboard Streamlit

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard.py
```

Dashboard : http://localhost:8501

## 13. Guide d'utilisation

1. Accéder à la page Analyse réseau.
2. Sélectionner un modèle.
3. Choisir un fichier CSV ou le dataset de test.
4. Sélectionner un mode d'échantillonnage.
5. Lancer l'analyse.
6. Consulter les statistiques et les alertes.
7. Sélectionner un flux dans la page Explicabilité SHAP.
8. Générer son explication.
9. Consulter les performances et exporter les résultats.

## 14. Tests

### Vérification de la syntaxe

```powershell
python -m py_compile api.py dashboard.py analyse_lots.py shap_dynamic.py test_v5.py
```

### Tests unitaires

```powershell
python test_v5.py
```

Ces tests vérifient l'échantillonnage, le traitement par lots et la cohérence des indices.

La validation complète avec les quatre modèles réels reste à effectuer dans le cadre de la recette finale.

## 15. État d'avancement

| Sprint | Description | Statut |
|---|---|---|
| 1 | Sélection des classes | Terminé |
| 2 | Audit et nettoyage | Terminé |
| 3 | Régression logistique | Terminé |
| 4 | Random Forest et Isolation Forest | Terminé |
| 5 | Deep Learning — MLP | Terminé |
| 6 | SHAP et calibration | Terminé |
| 7 | FastAPI et dashboard | Implémenté — validation finale en cours |
| 8 | Tests et évaluation | À réaliser |
| 9 | Comparaison et démonstration finale | À réaliser |

## 16. Limites et perspectives

Sentinel-XDR est un prototype académique de détection d'intrusions réseau.

Ses principales limites sont :

- Classification limitée à six catégories.
- Absence de capture réseau en temps réel.
- Analyse basée sur des caractéristiques réseau déjà extraites.
- Persistance des fausses alertes et des confusions entre familles.
- Temps de calcul des explications SHAP dynamiques.
- Absence de réponse automatique aux incidents.

Les perspectives comprennent l'intégration de nouvelles sources de données, l'amélioration de la généralisation des modèles et l'évaluation sur des environnements réseau représentatifs.

---

**Sentinel-XDR — Projet académique d'intelligence artificielle appliquée à la cybersécurité.**