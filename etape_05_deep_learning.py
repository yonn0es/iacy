
"""
============================================================
PROJET : Sentinel-XDR
SPRINT 5 : Deep Learning - MLP optimise (configuration V5)
============================================================

OBJECTIF GENERAL :
Developper un reseau de neurones capable de classifier
les flux reseau parmi six familles :

- Normal
- Generic
- Exploits
- Fuzzers
- DoS
- Reconnaissance

OBJECTIFS SPECIFIQUES :
1. Reutiliser les donnees nettoyees du sprint 2.
2. Reutiliser le pretraitement des sprints 3 et 4.
3. Construire un reseau de neurones multicouche.
4. Gerer le desequilibre des classes.
5. Utiliser un ensemble de validation independant.
6. Limiter le risque de surapprentissage.
7. Evaluer les performances du modele.
8. Generer des graphiques pour analyser les resultats.
9. Sauvegarder le modele pour sa future integration
   dans une API et un dashboard.

============================================================
"""


# ==========================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ==========================================================

# copy permet de conserver une copie independante
# du meilleur modele obtenu pendant l'entrainement.
import copy

# time permet de mesurer les temps d'entrainement
# et de prediction du modele.
import time

# Path facilite la gestion des fichiers et des dossiers.
from pathlib import Path

# joblib permet de sauvegarder un modele deja entraine
# afin de le reutiliser sans refaire l'apprentissage.
import joblib

# NumPy permet de manipuler les tableaux numeriques
# et d'effectuer des operations mathematiques.
import numpy as np

# Pandas permet de lire et manipuler les datasets CSV.
import pandas as pd

# Matplotlib permet de generer les graphiques.
import matplotlib

# Le backend Agg permet d'enregistrer les graphiques
# sous forme d'images sans ouvrir de fenetre graphique.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# MLPClassifier est l'implementation de Scikit-learn
# d'un reseau de neurones multicouche pour la classification.
from sklearn.neural_network import MLPClassifier

# Permet de diviser le dataset en plusieurs ensembles.
from sklearn.model_selection import train_test_split

# Permet d'attribuer des poids aux exemples
# pour compenser le desequilibre des classes.
from sklearn.utils.class_weight import compute_sample_weight

# Importation des metriques d'evaluation.
from sklearn.metrics import (
    log_loss,                # Fonction de cout Cross-Entropy
    f1_score,                # Mesure precision et recall
    classification_report,   # Rapport detaille par classe
    ConfusionMatrixDisplay,  # Matrice de confusion graphique
)

# Pipeline permet de regrouper le pretraitement
# et le modele dans un seul objet.
from sklearn.pipeline import Pipeline


# ==========================================================
# 2. REUTILISATION DU TRAVAIL DES SPRINTS PRECEDENTS
# ==========================================================

# On importe les constantes et fonctions du sprint 3
# afin d'eviter la duplication du code.

from etape_03_baseline import (

    # Colonnes categorielles : proto, service, state.
    COLONNES_MOTS,

    # Liste des six familles retenues.
    FAMILLES,

    # Chemin du dataset d'entrainement nettoye.
    FICHIER_APPRENTISSAGE,

    # Chemin du dataset de test nettoye.
    FICHIER_EXAMEN,

    # Fonction qui separe les caracteristiques X
    # de la classe cible y.
    separer_indices_et_reponse,
)


# On reutilise egalement les fonctions du sprint 4.

from etape_04_modeles_ml import (

    # Construit le pretraitement :
    # OneHotEncoder + StandardScaler.
    preparer,

    # Calcule les metriques multiclasses :
    # Accuracy, Macro-F1, Recall, FPR et FNR.
    mesurer_familles,

    # Evalue uniquement la distinction
    # entre trafic normal et trafic malveillant.
    mesurer_normal_ou_attaque,

    # Affiche les performances du modele.
    afficher_familles,
)


# ==========================================================
# 3. CONFIGURATION GENERALE
# ==========================================================

# Fixer une graine aleatoire facilite la reproduction
# des resultats lors de plusieurs executions.
RANDOM_STATE = 0

# Une epoch correspond a un passage complet
# sur les donnees d'entrainement.
#
# Le modele pourra effectuer au maximum 60 epochs.
MAX_EPOCHS = 60

# Nombre maximal d'epochs consecutives sans
# amelioration suffisante avant l'arret de l'apprentissage.
PATIENCE = 8

# Amelioration minimale du Macro-F1 de validation
# pour considerer que le modele a progresse.
MIN_DELTA = 0.0001

# Dossier dans lequel le modele entraine sera sauvegarde.
DOSSIER_MODELES = Path("modeles")

# Dossier contenant les graphiques et les metriques.
DOSSIER_RESULTATS = Path("resultats")


# ==========================================================
# 4. FONCTION DE VISUALISATION DES PERFORMANCES
# ==========================================================

def sauvegarder_graphiques(historique, y_test, predictions):
    """
    Cette fonction genere deux images :

    1. Les courbes d'apprentissage :
       - Train Loss
       - Validation Loss
       - Validation Macro-F1

    2. La matrice de confusion du modele.

    Parametres :
    historique  : metriques enregistrees a chaque epoch.
    y_test      : veritables classes du dataset de test.
    predictions : classes predites par le modele.
    """

    # Creation de la liste des epochs effectuees.
    # Exemple : 1, 2, 3, ..., 60.
    epochs = range(1, len(historique["train_loss"]) + 1)

    # Creation d'une figure contenant deux graphiques
    # places horizontalement.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ------------------------------------------------------
    # GRAPHIQUE 1 : EVOLUTION DE LA LOSS
    # ------------------------------------------------------

    # Train Loss :
    # erreur du modele sur les donnees d'entrainement.
    axes[0].plot(
        epochs,
        historique["train_loss"],
        label="Train Loss"
    )

    # Validation Loss :
    # erreur du modele sur des donnees non utilisees
    # pour la mise a jour de ses poids.
    axes[0].plot(
        epochs,
        historique["val_loss"],
        label="Validation Loss"
    )

    # Ces deux courbes permettent notamment
    # de rechercher des signes de surapprentissage.
    #
    # Exemple :
    # Train Loss diminue mais Validation Loss augmente.
    # Cela peut indiquer un overfitting.

    axes[0].set_title("Evolution de la fonction de cout")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # ------------------------------------------------------
    # GRAPHIQUE 2 : EVOLUTION DU MACRO-F1
    # ------------------------------------------------------

    # Le Macro-F1 donne la meme importance
    # a chacune des six classes.
    #
    # Cette metrique est interessante lorsque
    # les classes sont desequilibrees.

    axes[1].plot(
        epochs,
        historique["val_f1"],
        label="Validation Macro-F1"
    )

    axes[1].set_title("Evolution du Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Ajuste automatiquement l'espacement des graphiques.
    fig.tight_layout()

    # Enregistre la figure sous forme d'image PNG.
    # dpi=150 definit la resolution de l'image.
    fig.savefig(
        DOSSIER_RESULTATS / "mlp_final_apprentissage.png",
        dpi=150
    )

    # Libere la memoire utilisee par la figure.
    plt.close(fig)

    # ------------------------------------------------------
    # GRAPHIQUE 3 : MATRICE DE CONFUSION
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 7))

    # La matrice de confusion compare :
    # - les veritables classes ;
    # - les classes predites.
    #
    # Les lignes representent les classes reelles.
    # Les colonnes representent les classes predites.
    #
    # La diagonale contient les bonnes classifications.
    # Les autres cases contiennent les erreurs.

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=FAMILLES,
        cmap="Blues",
        xticks_rotation=45,
        ax=ax,
        values_format="d"
    )

    ax.set_title("Matrice de confusion - MLP")

    fig.tight_layout()

    # Sauvegarde de la matrice de confusion.
    fig.savefig(
        DOSSIER_RESULTATS / "mlp_final_confusion_test.png",
        dpi=150
    )

    plt.close(fig)


# ==========================================================
# 5. PROGRAMME PRINCIPAL
# ==========================================================

def main():

    print("=" * 60)
    print("ETAPE 5 - DEEP LEARNING : MLP")
    print("=" * 60)

    # Creation automatique des dossiers de sortie.
    # exist_ok=True evite une erreur si le dossier existe.
    DOSSIER_MODELES.mkdir(exist_ok=True)
    DOSSIER_RESULTATS.mkdir(exist_ok=True)


    # ======================================================
    # 5.1. CHARGEMENT DES DATASETS
    # ======================================================

    # Chargement du dataset nettoye au sprint 2.
    # Il contient 103393 observations.
    apprentissage = pd.read_csv(FICHIER_APPRENTISSAGE)

    # Chargement du dataset de test.
    # Il contient 53813 observations.
    examen = pd.read_csv(FICHIER_EXAMEN)

    # Separation des caracteristiques et de la cible.
    #
    # X : les caracteristiques du trafic reseau.
    # y : la veritable famille du trafic (attack_cat).
    #
    # La fonction retire attack_cat et label de X
    # afin d'eviter de fournir la reponse au modele.

    X, y = separer_indices_et_reponse(apprentissage)

    X_test, y_test = separer_indices_et_reponse(examen)


    # ======================================================
    # 5.2. SEPARATION TRAIN / VALIDATION / TEST
    # ======================================================

    # Le dataset d'entrainement initial est divise en :
    #
    # 80 % : Training Set
    # 20 % : Validation Set
    #
    # Le dataset de test officiel reste separe.
    #
    # Training Set :
    # sert a apprendre les poids du reseau.
    #
    # Validation Set :
    # sert a suivre les performances pendant
    # l'entrainement et a selectionner le meilleur modele.
    #
    # Test Set :
    # sert a effectuer l'evaluation finale.

    X_train, X_val, y_train, y_val = train_test_split(

        # Caracteristiques reseau.
        X,

        # Classes reelles.
        y,

        # 20 % des donnees pour la validation.
        test_size=0.20,

        # Conserve approximativement les proportions
        # des six classes dans les deux ensembles.
        stratify=y,

        # Facilite la reproduction de la separation.
        random_state=RANDOM_STATE
    )

    print("\nRepartition des donnees :")
    print(f"Train      : {len(X_train)}")
    print(f"Validation : {len(X_val)}")
    print(f"Test       : {len(X_test)}")


    # ======================================================
    # 5.3. PRETRAITEMENT DES DONNEES
    # ======================================================

    # Le reseau de neurones ne traite que des nombres.
    #
    # Notre dataset contient :
    # - 39 colonnes numeriques ;
    # - 3 colonnes categorielles.
    #
    # Les colonnes categorielles sont :
    # proto, service et state.

    # Recuperation des noms des colonnes numeriques.
    colonnes_chiffres = [
        c for c in X_train.columns
        if c not in COLONNES_MOTS
    ]

    # Reutilisation du pretraitement du sprint 4.
    #
    # OneHotEncoder :
    # transforme les categories en colonnes numeriques.
    #
    # StandardScaler :
    # centre et reduit les variables numeriques.

    preparation = preparer(colonnes_chiffres)

    # fit_transform() effectue deux operations :
    #
    # fit :
    # apprend les categories, moyennes et ecarts-types
    # uniquement a partir du Training Set.
    #
    # transform :
    # applique ensuite les transformations apprises.

    X_train_pret = preparation.fit_transform(X_train)

    # Pour la validation, on utilise seulement transform().
    #
    # Il ne faut pas recalculer les parametres
    # de pretraitement sur les donnees de validation.
    #
    # Cela evite une fuite d'informations
    # entre les ensembles de donnees.

    X_val_pret = preparation.transform(X_val)

    # Conversion des donnees en float32.
    #
    # Un float32 utilise 4 octets,
    # contre 8 octets pour un float64.
    #
    # Cette conversion reduit la consommation de memoire
    # des tableaux utilises pendant l'entrainement.

    X_train_pret = X_train_pret.astype(np.float32)
    X_val_pret = X_val_pret.astype(np.float32)

    print("\nCaracteristiques :")
    print(f"Avant encodage : {X_train.shape[1]}")
    print(f"Apres encodage : {X_train_pret.shape[1]}")

    # Le nombre de caracteristiques augmente apres
    # OneHotEncoder, car une colonne categorielle
    # peut devenir plusieurs colonnes numeriques.


    # ======================================================
    # 5.4. GESTION DU DESEQUILIBRE DES CLASSES
    # ======================================================

    # Le dataset contient beaucoup plus de flux Normal
    # que de flux DoS ou Generic.
    #
    # Sans correction, le modele pourrait privilegier
    # les classes majoritaires.
    #
    # compute_sample_weight attribue un poids
    # a chaque observation d'entrainement.
    #
    # Formule du poids d'une classe :
    #
    # poids = nombre total d'observations /
    #         (nombre de classes * effectif de la classe)
    #
    # Une classe minoritaire obtient un poids plus eleve.
    # Une classe majoritaire obtient un poids plus faible.
    #
    # Nous ne supprimons ni ne dupliquons les observations.

    poids = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    # Ponderation moderee retenue apres les experiences V1 a V5.
    poids = np.sqrt(poids)
    poids = poids / poids.mean()
    print("\nPonderation moderee des classes :")

    # Conversion des classes en tableau NumPy.
    y_train_array = y_train.to_numpy()

    # Affichage du poids attribue a chaque famille.
    for famille in FAMILLES:

        # Selection des observations de cette famille,
        # puis calcul de leur poids moyen.
        poids_famille = poids[
            y_train_array == famille
        ].mean()

        print(
            f"  {famille:16} "
            f"poids = {poids_famille:.3f}"
        )


    # ======================================================
    # 5.5. CONSTRUCTION DU RESEAU DE NEURONES
    # ======================================================

    # Architecture du MLP :
    #
    # Couche d'entree :
    # nombre de caracteristiques apres encodage.
    #
    # Couche cachee 1 : 128 neurones.
    # Couche cachee 2 : 64 neurones.
    # Couche cachee 3 : 32 neurones.
    #
    # Couche de sortie : 6 neurones.
    #
    # Scikit-learn determine automatiquement
    # les dimensions d'entree et de sortie.

    modele = MLPClassifier(

        # Trois couches cachees contenant
        # respectivement 128, 64 et 32 neurones.
        #
        # Architecture V5 retenue selon le Macro-F1 de validation.
        hidden_layer_sizes=(128, 64, 32),

        # ReLU : Rectified Linear Unit.
        #
        # Formule : f(x) = max(0, x)
        #
        # Introduit de la non-linearite dans le reseau
        # afin d'apprendre des relations complexes.
        activation="relu",

        # Adam est l'algorithme d'optimisation.
        #
        # Il ajuste les poids et les biais du reseau
        # a partir des gradients calcules
        # pendant la retropropagation.
        solver="adam",

        # Coefficient de regularisation L2.
        #
        # Penalise les poids trop importants
        # pour limiter le risque de surapprentissage.
        alpha=0.0001,

        # Nombre d'observations traitees dans un mini-lot
        # avant une mise a jour des poids.
        batch_size=256,

        # Learning Rate : taux d'apprentissage initial.
        #
        # Controle l'amplitude des mises a jour
        # effectuees par l'optimiseur.
        learning_rate_init=0.001,

        # Facilite la reproductibilite.
        random_state=RANDOM_STATE,

        # Melange les observations pendant l'apprentissage.
        shuffle=True,

        # On desactive l'Early Stopping interne
        # car nous allons implementer notre propre
        # mecanisme base sur le Macro-F1 de validation.
        early_stopping=False
    )

    # Recuperation des six classes uniques.
    #
    # partial_fit() doit connaitre toutes les classes
    # possibles des son premier appel.
    classes = np.unique(y_train_array)


    # ======================================================
    # 5.6. INITIALISATION DU SUIVI DE L'APPRENTISSAGE
    # ======================================================

    # Ce dictionnaire conserve les metriques
    # obtenues a chaque epoch.

    historique = {

        # Cross-Entropy sur les donnees d'entrainement.
        "train_loss": [],

        # Cross-Entropy sur les donnees de validation.
        "val_loss": [],

        # Macro-F1 sur les donnees de validation.
        "val_f1": []
    }

    # Variables utilisees par notre Early Stopping.

    # Contiendra une copie du meilleur modele.
    meilleur_modele = None

    # Initialise le meilleur score a moins l'infini
    # pour que le premier score obtenu soit accepte.
    meilleur_f1 = -np.inf

    # Numero de l'epoch du meilleur modele retenu.
    meilleur_epoch = 0

    # Nombre d'epochs consecutives sans
    # amelioration suffisante.
    compteur_patience = 0


    # ======================================================
    # 5.7. ENTRAINEMENT PROGRESSIF DU MLP
    # ======================================================

    print("\nEntrainement du MLP...")
    print("-" * 60)

    # Debut du chronometre.
    debut = time.perf_counter()

    # Boucle d'apprentissage :
    # au maximum 60 passages sur le Training Set.

    for epoch in range(1, MAX_EPOCHS + 1):

        # --------------------------------------------------
        # A. APPRENTISSAGE DU RESEAU
        # --------------------------------------------------

        # partial_fit() effectue une iteration
        # d'apprentissage sur les donnees fournies.
        #
        # Le reseau realise notamment :
        #
        # 1. Forward Propagation :
        #    calcul des predictions.
        #
        # 2. Cross-Entropy :
        #    calcul de l'erreur.
        #
        # 3. Backpropagation :
        #    calcul des gradients de l'erreur.
        #
        # 4. Adam :
        #    mise a jour des poids et des biais.
        #
        # sample_weight donne davantage d'importance
        # aux observations des classes minoritaires.

        modele.partial_fit(
            X_train_pret,
            y_train_array,
            classes=classes,
            sample_weight=poids
        )


        # --------------------------------------------------
        # B. CALCUL DES PROBABILITES
        # --------------------------------------------------

        # predict_proba() retourne les probabilites
        # estimees pour chacune des six classes.
        #
        # Exemple fictif :
        #
        # Normal         : 0.05
        # Generic        : 0.03
        # Exploits       : 0.12
        # Fuzzers        : 0.04
        # DoS            : 0.72
        # Reconnaissance : 0.04
        #
        # La somme des probabilites est egale a 1.
        #
        # Scikit-learn utilise automatiquement Softmax
        # pour la sortie de cette classification multiclasse.

        proba_train = modele.predict_proba(
            X_train_pret
        )

        proba_val = modele.predict_proba(
            X_val_pret
        )

        # predict() retourne directement la classe
        # ayant la probabilite maximale.
        pred_val = modele.predict(X_val_pret)


        # --------------------------------------------------
        # C. CALCUL DE LA CROSS-ENTROPY
        # --------------------------------------------------

        # La Cross-Entropy mesure la qualite
        # des probabilites predites par le reseau.
        #
        # Pour une observation :
        # Loss = -log(probabilite de la vraie classe)
        #
        # Plus la probabilite de la vraie classe
        # est elevee, plus la Loss est faible.
        #
        # Ici, les deux Loss affichees sont non ponderees.
        # Elles servent au suivi des performances.
        #
        # Elles ne correspondent donc pas exactement
        # a la fonction de cout ponderee et regularisee
        # utilisee pendant l'optimisation.

        train_loss = log_loss(
            y_train,
            proba_train,
            labels=modele.classes_
        )

        val_loss = log_loss(
            y_val,
            proba_val,
            labels=modele.classes_
        )


        # --------------------------------------------------
        # D. CALCUL DU MACRO-F1 DE VALIDATION
        # --------------------------------------------------

        # Le F1-score combine la precision et le recall.
        #
        # F1 = 2 * Precision * Recall /
        #          (Precision + Recall)
        #
        # Macro-F1 :
        # moyenne des F1-scores des six classes.
        #
        # Chaque classe a la meme importance,
        # quel que soit son nombre d'observations.
        #
        # zero_division=0 evite les avertissements
        # lorsqu'une metrique ne peut pas etre calculee.

        val_f1 = f1_score(
            y_val,
            pred_val,
            labels=FAMILLES,
            average="macro",
            zero_division=0
        )


        # --------------------------------------------------
        # E. ENREGISTREMENT DES METRIQUES
        # --------------------------------------------------

        # append() ajoute les valeurs de cette epoch
        # dans l'historique d'apprentissage.

        historique["train_loss"].append(train_loss)
        historique["val_loss"].append(val_loss)
        historique["val_f1"].append(val_f1)

        # Affichage des performances en temps reel
        # dans le terminal.

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )


        # --------------------------------------------------
        # F. EARLY STOPPING
        # --------------------------------------------------

        # L'Early Stopping permet d'arreter
        # l'entrainement lorsqu'il ne progresse plus.
        #
        # Nous surveillons le Macro-F1 de validation,
        # et non les performances du dataset de test.
        #
        # Si le score augmente de plus de MIN_DELTA,
        # nous considerons que le modele a progresse.

        if val_f1 > meilleur_f1 + MIN_DELTA:

            # Enregistrement du nouveau meilleur score.
            meilleur_f1 = val_f1

            # Enregistrement du numero de l'epoch.
            meilleur_epoch = epoch

            # deepcopy() conserve une copie independante
            # du modele et de ses parametres appris.
            #
            # Une simple affectation ne suffirait pas,
            # car les epochs suivantes continueraient
            # a modifier le meme objet.
            meilleur_modele = copy.deepcopy(modele)

            # Reinitialisation du compteur de patience.
            compteur_patience = 0

        else:

            # Aucune amelioration suffisante.
            # On augmente le compteur.
            compteur_patience += 1

        # Si le modele ne progresse plus suffisamment
        # pendant 8 epochs consecutives, on arrete.

        if compteur_patience >= PATIENCE:

            print("\nEarly Stopping active.")

            # break permet de sortir de la boucle for.
            break


    # ======================================================
    # 5.8. RECUPERATION DU MEILLEUR MODELE
    # ======================================================

    # Calcul du temps total d'apprentissage,
    # incluant le suivi des metriques par epoch.
    duree_apprentissage = time.perf_counter() - debut

    # On recupere le meilleur modele de validation
    # retenu par notre mecanisme d'Early Stopping.
    #
    # Il ne s'agit pas necessairement du modele
    # obtenu pendant la derniere epoch.

    modele = meilleur_modele

    print("\nEntrainement termine.")
    print(f"Meilleure epoch : {meilleur_epoch}")
    print(f"Meilleur F1 validation : {meilleur_f1:.4f}")
    print(f"Temps total : {duree_apprentissage:.2f} s")


    # ======================================================
    # 5.9. CONSTRUCTION DU PIPELINE FINAL
    # ======================================================

    # Le pipeline regroupe deux composants deja ajustes :
    #
    # 1. preparation :
    #    OneHotEncoder et StandardScaler.
    #
    # 2. modele :
    #    le reseau de neurones MLP entraine.
    #
    # Cela permet de fournir directement
    # des caracteristiques reseau brutes au pipeline.
    #
    # Le pipeline applique automatiquement
    # les transformations avant la prediction.

    pipeline_final = Pipeline(
        steps=[
            ("preparer", preparation),
            ("apprendre", modele)
        ]
    )

    # On ne rappelle pas fit() ici,
    # car les deux composants sont deja entraines.


    # ======================================================
    # 5.10. EVALUATION FINALE SUR LE TEST SET
    # ======================================================

    # Le Test Set n'a pas ete utilise pour entrainer
    # les poids ni selectionner les epochs du MLP.
    #
    # Il sert maintenant a evaluer le modele final.

    # Evaluation de validation avant toute evaluation du test.
    pred_validation = pipeline_final.predict(X_val)
    mesures_validation = mesurer_familles(y_val, pred_validation)
    afficher_familles("MLP final - Validation", mesures_validation)
    # Le test avait deja ete consulte lors de V1 : limite experimentale.
    debut = time.perf_counter()

    # Prediction des classes des 53813 flux de test.
    #
    # Le pipeline effectue automatiquement :
    # - le pretraitement ;
    # - la propagation avant ;
    # - la classification.

    predictions = pipeline_final.predict(X_test)

    # Mesure du temps de prediction total,
    # incluant le pretraitement.
    duree_prediction = time.perf_counter() - debut

    # Reutilisation de la fonction du sprint 4.
    #
    # Elle calcule :
    # - Accuracy multiclasse ;
    # - Macro-F1 ;
    # - Recall par classe ;
    # - taux de fausses alertes ;
    # - taux d'attaques manquees.

    mesures = mesurer_familles(
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print("RESULTATS FINAUX")
    print("=" * 60)

    afficher_familles("MLP - Deep Learning", mesures)


    # ======================================================
    # 5.11. EVALUATION BINAIRE
    # ======================================================

    # En plus de la classification en six familles,
    # nous voulons savoir si le modele distingue
    # correctement le trafic normal du trafic malveillant.
    #
    # Toute prediction differente de Normal
    # est consideree comme une prediction d'attaque.
    #
    # predictions != "Normal" retourne un tableau
    # de valeurs True ou False.
    #
    # True  : attaque.
    # False : trafic normal.

    mesures_binaires = mesurer_normal_ou_attaque(
        y_test,
        predictions != "Normal"
    )

    print(
        "Accuracy binaire : "
        f"{mesures_binaires['bonnes_binaires'] * 100:.2f}%"
    )

    print(
        "Temps de prediction : "
        f"{duree_prediction:.3f} s"
    )


    # ======================================================
    # 5.12. RAPPORT DE CLASSIFICATION
    # ======================================================

    # classification_report() affiche les metriques
    # pour chacune des six classes.
    #
    # Precision :
    # parmi les flux predits dans une classe,
    # combien appartiennent reellement a cette classe ?
    #
    # Recall :
    # parmi les vrais flux d'une classe,
    # combien ont ete correctement identifies ?
    #
    # F1-score :
    # moyenne harmonique de Precision et Recall.
    #
    # Support :
    # nombre reel d'observations de chaque classe
    # dans le dataset de test.

    print("\nRapport de classification :")

    print(
        classification_report(
            y_test,
            predictions,
            labels=FAMILLES,
            zero_division=0
        )
    )


    # ======================================================
    # 5.13. SAUVEGARDE DES GRAPHIQUES
    # ======================================================

    # Appel de la fonction definie au debut du script.
    #
    # Elle genere :
    # - les courbes d'apprentissage ;
    # - la matrice de confusion.

    sauvegarder_graphiques(
        historique,
        y_test,
        predictions
    )

    # Conversion du dictionnaire historique
    # en tableau Pandas.
    #
    # Chaque ligne contient les metriques
    # d'une iteration d'apprentissage.
    #
    # Les epochs sont numerotees a partir de 1.

    tableau_historique = pd.DataFrame(historique)
    tableau_historique.index += 1
    tableau_historique.to_csv(
        DOSSIER_RESULTATS / "mlp_final_historique.csv",
        index_label="epoch"
    )


    # ======================================================
    # 5.14. SAUVEGARDE DU MODELE ENTRAINE
    # ======================================================

    # Definition du chemin du fichier de sauvegarde.
    chemin_modele = DOSSIER_MODELES / "mlp_final_pipeline.joblib"

    # joblib.dump() sauvegarde le pipeline complet :
    #
    # - categories apprises par OneHotEncoder ;
    # - moyennes et ecarts-types du StandardScaler ;
    # - architecture du MLP ;
    # - poids et biais appris ;
    # - classes de sortie.
    #
    # Cette sauvegarde permettra de charger le modele
    # dans les prochains sprints sans le reentrainer.
    #
    # Important : ne charger que des fichiers joblib
    # provenant de sources de confiance.

    joblib.dump(
        pipeline_final,
        chemin_modele
    )


    # ======================================================
    # 5.15. AFFICHAGE DES FICHIERS GENERES
    # ======================================================

    print("\nFichiers generes :")
    print(f"Modele : {chemin_modele}")
    print("resultats/mlp_final_apprentissage.png")
    print("resultats/mlp_final_confusion_test.png")
    print("resultats/mlp_final_historique.csv")

    # Comparaison controlee : memes donnees train/validation/test pour les
    # trois classifieurs. Les baselines sont reentrainees sur le meme train.
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    cles = ("bonnes", "macro_f1", "fausses_alertes", "attaques_ratees")
    lignes = []
    def ajouter(nom, ensemble, scores):
        lignes.append({"modele": nom, "ensemble": ensemble,
                       **{cle: scores[cle] for cle in cles}})

    ajouter("MLP final", "validation", mesures_validation)
    ajouter("MLP final", "test", mesures)
    for nom, classifieur in (
        ("Regression logistique", LogisticRegression(max_iter=2000, tol=1e-3, class_weight="balanced")),
        ("Random Forest", RandomForestClassifier(n_estimators=80, max_depth=20,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1)),
    ):
        baseline = Pipeline([("preparer", preparer(colonnes_chiffres)),
                             ("apprendre", classifieur)])
        baseline.fit(X_train, y_train)
        for ensemble, donnees, cible in (("validation", X_val, y_val), ("test", X_test, y_test)):
            ajouter(nom, ensemble, mesurer_familles(cible, baseline.predict(donnees)))
    tableau = pd.DataFrame(lignes)
    print("\nComparaison ML / DL sur les memes ensembles :")
    print(tableau.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    tableau.to_csv(DOSSIER_RESULTATS / "mlp_final_comparaison.csv", index=False)
    # Rapport detaille et metadonnees du modele final.
    pd.DataFrame(classification_report(y_test, predictions, labels=FAMILLES,
        zero_division=0, output_dict=True)).T.to_csv(DOSSIER_RESULTATS / "mlp_final_rapport_test.csv")
    pd.DataFrame([{"meilleure_epoch": meilleur_epoch, "temps_entrainement_s": duree_apprentissage,
        "temps_prediction_test_s": duree_prediction, "accuracy_binaire_test": mesures_binaires["bonnes_binaires"],
        "parametres": sum(a.size for a in modele.coefs_ + modele.intercepts_)}]).to_csv(
        DOSSIER_RESULTATS / "mlp_final_metadata.csv", index=False)

    print("\nSprint 5 termine.")


# ==========================================================
# 6. POINT D'ENTREE DU PROGRAMME
# ==========================================================

# Cette condition permet d'executer main()
# uniquement lorsque ce fichier est lance directement.
#
# Si ce fichier est importe dans un autre script,
# l'entrainement ne demarre pas automatiquement.
#
# Cela facilite la reutilisation du code
# dans les prochains sprints.

if __name__ == "__main__":
    main()
