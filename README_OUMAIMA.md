# Sentinel-XDR — Système intelligent de détection des intrusions réseau

## 1. Présentation du projet

Sentinel-XDR est un projet académique d'intelligence artificielle appliquée à la cybersécurité. Il consiste à développer un système intelligent capable d'analyser des flux réseau, de détecter les intrusions et de classifier les différentes familles d'attaques.

Le projet repose sur l'apprentissage automatique, l'apprentissage profond et l'intelligence artificielle explicable.

Une application interactive permet de centraliser les fonctionnalités de détection, d'analyse, d'explication et d'évaluation des modèles.

## 2. Objectifs du projet

- Détecter les comportements réseau malveillants.
- Identifier les différentes familles d'attaques.
- Comparer les performances des modèles d'intelligence artificielle.
- Réduire le taux de fausses alertes.
- Améliorer la fiabilité des probabilités prédites.
- Expliquer les décisions prises par les modèles.
- Développer une interface interactive d'analyse de sécurité.

## 3. Architecture générale

```mermaid
graph TD
    A[Jeu de données UNSW-NB15] --> B[Préparation des données]
    B --> C[Forêt aléatoire]
    B --> D[Réseau de neurones MLP]
    C --> E[Calibration des probabilités]
    D --> E
    C --> F[API de prédiction]
    D --> F
    E --> F
    F --> G[Tableau de bord Streamlit]
    G --> H[Analyse des flux réseau]
    G --> I[Détection des menaces]
    G --> J[Explication des prédictions]
    G --> K[Évaluation des performances]
```

## 4. Technologies utilisées

| Technologie | Rôle dans le projet |
|---|---|
| Python | Langage de développement |
| Pandas | Manipulation et préparation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Entraînement et évaluation des modèles |
| SHAP | Explication des décisions des modèles |
| Joblib | Sauvegarde et chargement des modèles |
| FastAPI | Développement de l'interface de programmation |
| Uvicorn | Serveur de l'interface de programmation |
| Streamlit | Développement de l'interface utilisateur |
| Plotly | Visualisation interactive |
| Matplotlib | Génération des graphiques |
| Git et GitHub | Gestion des versions et collaboration |

## 5. Jeu de données UNSW-NB15

Le jeu de données UNSW-NB15 contient des caractéristiques décrivant des flux réseau normaux et malveillants.

Six catégories ont été retenues :

| Catégorie | Description |
|---|---|
| Normal | Trafic réseau légitime |
| Generic | Attaques génériques |
| Exploits | Exploitation de vulnérabilités |
| Fuzzers | Envoi de données inattendues à un système |
| DoS | Attaques par déni de service |
| Reconnaissance | Collecte d'informations sur un réseau |

Après nettoyage et suppression des doublons, les données sont réparties comme suit :

| Ensemble | Nombre de flux |
|---|---:|
| Apprentissage | 103 393 |
| Test | 53 813 |

Les modèles utilisent 42 caractéristiques réseau, dont trois variables catégorielles : `proto`, `service` et `state`.

Les colonnes `attack_cat` et `label` représentent les classes réelles et sont exclues des variables d'entrée afin d'éviter les fuites de données.

## 6. Travaux réalisés durant les sprints 1 à 4

Les quatre premiers sprints constituent la base du projet :

- Sprint 1 : sélection des familles d'attaques.
- Sprint 2 : audit, nettoyage et préparation des données.
- Sprint 3 : développement d'un modèle de référence basé sur la régression logistique.
- Sprint 4 : expérimentation avec les modèles Random Forest et Isolation Forest.

La documentation originale de ces étapes est disponible dans le fichier [README.md](README.md).

Les sections suivantes présentent en détail les contributions réalisées durant les sprints 5, 6 et 7.

## 7. Sprint 5 — Apprentissage profond

### 7.1. Objectif

Développer un modèle d'apprentissage profond capable de classifier les flux réseau et comparer ses performances avec celles des modèles d'apprentissage automatique précédemment développés.

### 7.2. Modèle retenu

Le modèle retenu est un perceptron multicouche, appelé MLP.

Il s'agit d'un réseau de neurones artificiels capable d'apprendre des relations complexes entre les caractéristiques réseau et les différentes familles d'attaques.

### 7.3. Architecture du réseau de neurones

Le modèle final comporte trois couches cachées :

- Première couche : 128 neurones.
- Deuxième couche : 64 neurones.
- Troisième couche : 32 neurones.
- Couche de sortie : six catégories de trafic.

### 7.4. Préparation des données

Les opérations suivantes sont réalisées :

- Encodage des variables catégorielles.
- Standardisation des variables numériques.
- Séparation stratifiée des données d'apprentissage et de validation.
- Prise en compte du déséquilibre entre les classes.
- Exclusion des variables contenant les réponses attendues.

### 7.5. Optimisation du modèle

Plusieurs versions du MLP ont été expérimentées afin d'améliorer ses performances.

Les expérimentations portent notamment sur :

- Le nombre de couches cachées.
- Le nombre de neurones.
- La pondération des exemples.
- Les paramètres d'apprentissage.
- L'arrêt anticipé de l'entraînement pour limiter le surapprentissage.

Les différentes expérimentations sont conservées dans le dossier `experiences/`.

### 7.6. Évaluation du modèle

Les indicateurs utilisés sont :

- Le taux de classification correcte.
- Le score F1 macro.
- La précision.
- Le rappel.
- Le taux de fausses alertes.
- Le taux d'attaques non détectées.
- La matrice de confusion.

### 7.7. Sauvegarde du modèle

Le modèle final et les opérations de prétraitement sont sauvegardés dans une chaîne de traitement complète.

Fichier principal :

`etape_05_deep_learning.py`

Modèle final :

`modeles/mlp_final_pipeline.joblib`

Résultats expérimentaux :

`resultats/`

## 8. Sprint 6 — Explicabilité et calibration des modèles

### 8.1. Objectifs

Ce sprint vise à améliorer la transparence et la fiabilité des décisions produites par les modèles d'intelligence artificielle.

Il repose sur deux fonctionnalités principales :

- L'explication des prédictions avec SHAP.
- La calibration des probabilités.

### 8.2. Explicabilité des modèles avec SHAP

SHAP permet de mesurer la contribution de chaque caractéristique réseau dans la décision d'un modèle.

Cette méthode facilite la compréhension des prédictions et aide à identifier les facteurs responsables d'une classification.

### 8.3. Explicabilité globale

L'explicabilité globale permet d'identifier les caractéristiques les plus importantes dans le fonctionnement général du modèle.

Elle permet notamment :

- De comprendre les critères utilisés par le modèle.
- De comparer les caractéristiques importantes entre les modèles.
- D'étudier les différences entre les familles d'attaques.

### 8.4. Explicabilité locale

L'explicabilité locale permet de justifier la prédiction d'un flux réseau particulier.

Les situations étudiées comprennent :

- Les vrais positifs.
- Les vrais négatifs.
- Les faux positifs.
- Les faux négatifs.
- Les confusions entre familles d'attaques.

Des graphiques en cascade permettent de visualiser les contributions positives et négatives des caractéristiques.

### 8.5. Calibration des probabilités

Un modèle peut produire une probabilité élevée sans que celle-ci corresponde réellement à sa fréquence de réussite.

La calibration permet d'améliorer la correspondance entre les probabilités prédites et les résultats observés.

Deux méthodes ont été étudiées :

- La calibration sigmoïde.
- La calibration isotone.

La calibration isotone a été retenue pour les configurations finales de Random Forest et du MLP.

### 8.6. Indicateurs de calibration

Les indicateurs étudiés comprennent :

- L'erreur de calibration attendue (ECE).
- Le score de Brier.
- La perte logarithmique.
- Les courbes de fiabilité.
- Le taux de classification correcte.
- Le taux de fausses alertes.
- Le taux d'attaques non détectées.

### 8.7. Comparaison des résultats

| Modèle | Taux de classification correcte | F1 macro | Fausses alertes | Attaques non détectées | ECE |
|---|---:|---:|---:|---:|---:|
| Random Forest initial | 70,72 % | 0,680 | 34,39 % | 1,36 % | 9,43 % |
| Random Forest calibré | 74,82 % | 0,679 | 25,04 % | 6,47 % | 5,30 % |
| MLP initial | 68,94 % | 0,624 | 32,51 % | 2,05 % | 11,50 % |
| MLP calibré | 72,48 % | 0,613 | 26,00 % | 4,51 % | 6,83 % |

### 8.8. Interprétation des résultats

La calibration améliore la fiabilité des probabilités et réduit le taux de fausses alertes pour les deux modèles.

Random Forest calibré obtient le meilleur taux de classification correcte parmi les quatre configurations.

Cependant, la calibration entraîne également une augmentation du taux d'attaques non détectées.

Il existe donc un compromis entre la réduction des fausses alertes et la capacité à détecter les intrusions.

Une évaluation indépendante supplémentaire serait nécessaire pour confirmer la capacité de généralisation des modèles.

### 8.9. Fichiers produits

Script principal :

`etape_06_explicabilite_calibration.py`

Modèles sauvegardés :

- `random_forest_final_pipeline.joblib`
- `random_forest_calibration_finale.joblib`
- `mlp_final_pipeline.joblib`
- `mlp_calibration_finale.joblib`

Résultats de calibration :

`resultats/sprint_06/calibration/`

Résultats d'explicabilité :

`resultats/sprint_06/shap/`

## 9. Sprint 7 — Intégration et développement de l'application

### 9.1. Objectif

Transformer les modèles entraînés en une application interactive permettant d'analyser les flux réseau et de consulter les résultats de détection.

L'application repose sur deux composants :

- Une interface de programmation développée avec FastAPI.
- Un tableau de bord développé avec Streamlit.

### 9.2. Architecture de l'application

```mermaid
graph LR
    A[Utilisateur] --> B[Interface Streamlit]
    B --> C[API FastAPI]
    C --> D[Modèles entraînés]
    D --> C
    C --> B
    B --> E[Résultats et alertes]
    B --> F[Explications SHAP]
    B --> G[Indicateurs de performance]
```

### 9.3. Développement de l'interface de programmation

L'interface de programmation assure la communication entre le tableau de bord et les modèles d'intelligence artificielle.

Elle permet de charger les quatre configurations disponibles et de réaliser des prédictions individuelles ou par lots.

| Méthode | Point d'accès | Fonction |
|---|---|---|
| GET | `/health` | Vérifier l'état du serveur |
| GET | `/models` | Consulter les modèles disponibles |
| GET | `/schema` | Consulter les caractéristiques attendues |
| POST | `/predict` | Analyser un flux individuel |
| POST | `/predict/batch` | Analyser plusieurs flux |

Fichier principal : `api.py`.

### 9.4. Développement du tableau de bord

L'interface est inspirée des tableaux de bord utilisés dans les centres opérationnels de sécurité (SOC).

Elle est organisée en six pages.

#### Page 1 — Vue globale

- Nombre total de flux analysés.
- Nombre de flux normaux.
- Nombre de menaces détectées.
- Répartition des catégories prédites.
- Visualisation des statistiques générales.

#### Page 2 — Analyse réseau

- Importation de fichiers CSV.
- Sélection du modèle de détection.
- Sélection des flux à analyser.
- Lancement des prédictions.
- Consultation des résultats.
- Exportation des résultats.

#### Page 3 — Menaces détectées

- Affichage des flux identifiés comme malveillants.
- Identification des familles d'attaques.
- Consultation des probabilités prédites.
- Filtrage des alertes.
- Distinction entre alertes correctes et fausses alertes lorsque les classes réelles sont disponibles.

#### Page 4 — Explicabilité SHAP

- Consultation des résultats historiques du sprint 6.
- Sélection d'un flux de l'analyse courante.
- Génération d'une explication individuelle.
- Visualisation des contributions des caractéristiques réseau.

#### Page 5 — Performances

- Comparaison des quatre configurations.
- Consultation des résultats expérimentaux.
- Calcul des indicateurs de l'analyse courante lorsque les classes réelles sont disponibles.
- Visualisation de la matrice de confusion.

#### Page 6 — Schéma des données

- Présentation des caractéristiques réseau attendues.
- Identification des variables numériques et catégorielles.
- Consultation du format des données accepté par l'application.

### 9.5. Améliorations apportées à l'application

#### Modernisation de l'interface

- Création d'un thème sombre.
- Amélioration de la navigation.
- Intégration de graphiques interactifs.
- Organisation des indicateurs de sécurité.
- Amélioration de la lisibilité des résultats.

#### Gestion dynamique des analyses

- Conservation des résultats pendant la navigation.
- Synchronisation des informations entre les pages.
- Identification du modèle utilisé.
- Identification de la source des données.
- Réinitialisation des anciennes analyses.

#### Modes d'échantillonnage

Quatre modes d'analyse sont proposés :

- Analyse séquentielle.
- Échantillonnage aléatoire.
- Échantillonnage stratifié lorsque les classes réelles sont disponibles.
- Analyse complète du fichier.

#### Traitement par lots

Les flux sont répartis en lots de 5 000 éléments maximum par requête.

Cette fonctionnalité permet de traiter des fichiers plus volumineux tout en respectant les limites de l'interface de programmation.

Une barre de progression permet de suivre l'avancement de l'analyse.

#### Classification des alertes

Lorsque les classes réelles sont disponibles, les alertes peuvent être distinguées selon leur nature :

- Vrai positif : attaque correctement détectée.
- Faux positif : trafic normal identifié comme une attaque.
- Confusion multiclasse : attaque détectée, mais famille incorrectement identifiée.
- Alerte non vérifiée : absence de classe réelle permettant de confirmer la prédiction.

#### Explicabilité dynamique

La génération dynamique des explications SHAP permet d'étudier un flux sélectionné dans l'analyse courante.

Elle prend en compte le modèle utilisé et les opérations de prétraitement et de calibration.

Les explications obtenues sont approximatives et leur durée de calcul dépend du modèle sélectionné.

### 9.6. Fichiers principaux

| Fichier | Fonction |
|---|---|
| `api.py` | Interface de programmation et prédictions |
| `dashboard.py` | Interface utilisateur |
| `analyse_lots.py` | Échantillonnage et traitement par lots |
| `shap_dynamic.py` | Génération dynamique des explications |
| `test_api.py` | Tests de l'interface de programmation |
| `test_v5.py` | Tests des fonctionnalités d'analyse |
| `assets/style.css` | Personnalisation graphique |
| `.streamlit/config.toml` | Configuration du thème |

## 10. Organisation du projet

```text
iacy/
├── data/
├── modeles/
├── resultats/
│   └── sprint_06/
│       ├── calibration/
│       └── shap/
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
├── README.md
└── README_OUMAIMA.md
```

## 11. Installation du projet

### 11.1. Prérequis

- Python 3.13.
- Git.
- Un terminal PowerShell.
- Un environnement de développement, par exemple Visual Studio Code.

### 11.2. Récupération du projet

```powershell
git clone -b dev-oumaima https://github.com/yonn0es/iacy.git
cd iacy
```

### 11.3. Création de l'environnement virtuel

```powershell
python -m venv .venv
```

### 11.4. Activation de l'environnement virtuel

```powershell
.\.venv\Scripts\Activate.ps1
```

### 11.5. Installation des dépendances

```powershell
python -m pip install -r requirements.txt
```

### 11.6. Vérification des fichiers nécessaires

Les fichiers de données suivants doivent être disponibles :

```text
data/entrainement_6_classes.csv
data/examen_6_classes.csv
```

Les quatre modèles entraînés doivent également être présents dans le dossier `modeles/`.

Si les modèles sont disponibles, il n'est pas nécessaire de recommencer leur entraînement pour lancer l'application.

## 12. Lancement de l'application

L'application nécessite deux terminaux ouverts simultanément.

### 12.1. Premier terminal — Lancement du serveur FastAPI

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Adresse du serveur :

http://127.0.0.1:8000

Documentation interactive :

http://127.0.0.1:8000/docs

Vérification de l'état du serveur :

http://127.0.0.1:8000/health

### 12.2. Deuxième terminal — Lancement de l'interface Streamlit

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard.py
```

Adresse de l'application :

http://localhost:8501

Les deux terminaux doivent rester ouverts pendant l'utilisation de l'application.

## 13. Guide d'utilisation

1. Accéder à l'application Streamlit.
2. Ouvrir la page Analyse réseau.
3. Sélectionner un modèle.
4. Choisir le jeu de données de test ou importer un fichier CSV compatible.
5. Sélectionner un mode d'échantillonnage.
6. Lancer l'analyse.
7. Consulter les statistiques générales.
8. Examiner les menaces détectées.
9. Sélectionner un flux pour générer une explication SHAP.
10. Consulter les performances.
11. Exporter les résultats.

## 14. Reproduction des expérimentations

Pour reproduire les travaux des différents sprints, exécuter les scripts dans l'ordre suivant :

```powershell
python etape_01_choisir_classes.py
python etape_02_auditer_dataset.py
python etape_03_baseline.py
python etape_04_modeles_ml.py
python etape_05_deep_learning.py
python etape_06_explicabilite_calibration.py
```

Les fichiers UNSW-NB15 originaux doivent être disponibles avant de lancer les étapes de préparation.

La durée d'entraînement et de génération des explications dépend des ressources matérielles disponibles.

## 15. Tests et validation

### Vérification de la syntaxe

```powershell
python -m py_compile api.py dashboard.py analyse_lots.py shap_dynamic.py test_api.py test_v5.py
```

### Tests des fonctionnalités d'analyse

```powershell
python test_v5.py
```

Les tests concernent notamment :

- La sélection des flux.
- L'échantillonnage.
- Le traitement par lots.
- La cohérence des indices.
- La gestion des résultats.

La validation complète de l'application avec les quatre modèles réels sera approfondie durant le sprint 8.

## 16. État d'avancement du projet

| Sprint | Description | État |
|---|---|---|
| 1 | Sélection des familles d'attaques | Terminé |
| 2 | Audit et préparation des données | Terminé |
| 3 | Modèle de référence | Terminé |
| 4 | Apprentissage automatique | Terminé |
| 5 | Apprentissage profond | Terminé |
| 6 | Explicabilité et calibration | Terminé |
| 7 | Intégration et interface utilisateur | Développé, validation en cours |
| 8 | Tests et évaluation finale | À réaliser |
| 9 | Comparaison et démonstration finale | À réaliser |

## 17. Limites du projet

Malgré les résultats obtenus, le système présente certaines limites :

- La classification est limitée à six catégories.
- Certaines familles d'attaques présentent des caractéristiques similaires.
- Les modèles peuvent produire des fausses alertes.
- La calibration peut augmenter le nombre d'attaques non détectées.
- Les explications SHAP dynamiques nécessitent un temps de calcul supplémentaire.
- Le système ne dispose pas de capture réseau en temps réel.
- Le système ne réalise pas de réponse automatique aux incidents.

Sentinel-XDR constitue donc un prototype académique de détection intelligente des intrusions et non une solution XDR complète destinée à la production.

## 18. Perspectives d'amélioration

- Réaliser une campagne complète de tests.
- Mesurer les temps de réponse des modèles.
- Approfondir la comparaison des performances.
- Améliorer la détection des familles difficiles à classifier.
- Évaluer les modèles sur des données indépendantes.
- Intégrer de nouvelles sources de données réseau.
- Étudier la possibilité d'une analyse en temps réel.

## 19. Conclusion

Les sprints 5, 6 et 7 ont permis de compléter les travaux d'apprentissage automatique par un modèle d'apprentissage profond, des mécanismes d'explicabilité et de calibration, ainsi qu'une application interactive d'analyse de sécurité.

L'intégration de ces composants permet de centraliser la détection, la classification, l'explication et l'évaluation des flux réseau au sein d'une même interface.

Les prochaines étapes seront consacrées à la validation complète du système et à la démonstration comparative des modèles.

---

**Sentinel-XDR — Projet académique d'intelligence artificielle appliquée à la cybersécurité.**