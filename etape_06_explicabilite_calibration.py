
# ============================================================
# SENTINEL-XDR
# SPRINT 6 : EXPLICABILITE ET CALIBRATION
# Etape 6.2 : Preparation des modeles et des donnees
# ============================================================

from pathlib import Path
import argparse
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score, log_loss
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator 
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Reutilisation des fonctions des sprints precedents.
from etape_03_baseline import (
    COLONNES_MOTS,
    FAMILLES,
    FICHIER_APPRENTISSAGE,
    FICHIER_EXAMEN,
    separer_indices_et_reponse,
)

from etape_04_modeles_ml import preparer


# ============================================================
# 1. CONFIGURATION GENERALE
# ============================================================

RANDOM_STATE = 0

DOSSIER_MODELES = Path("modeles")
DOSSIER_RESULTATS = Path("resultats") / "sprint_06"

FICHIER_MLP = (
    DOSSIER_MODELES / "mlp_final_pipeline.joblib"
)

FICHIER_RF = (
    DOSSIER_MODELES / "random_forest_final_pipeline.joblib"
)
# Configuration des experiences SHAP.

TAILLE_REFERENCE_SHAP = 50
TAILLE_ECHANTILLON_SHAP = 60
NSAMPLES_KERNEL = 400

DOSSIER_SHAP = DOSSIER_RESULTATS / "shap"
DOSSIER_SHAP_LOCAL = DOSSIER_SHAP / "local"
# ============================================================
# 2. PREPARATION DES DONNEES
# ============================================================

def preparer_donnees():
    """
    Reproduire la separation du sprint 5,
    puis subdiviser la validation.
    """

    apprentissage = pd.read_csv(FICHIER_APPRENTISSAGE)
    examen = pd.read_csv(FICHIER_EXAMEN)

    # Separer les caracteristiques et la classe cible.
    # attack_cat et label ne doivent pas etre des entrees.

    X, y = separer_indices_et_reponse(apprentissage)

    X_test, y_test = separer_indices_et_reponse(examen)

    # Reproduire exactement le split du sprint 5.
    # Le MLP sauvegarde a ete entraine sur ce Train.

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Subdiviser la validation :
    # - calibration : ajustement des probabilites
    # - selection : comparaison des methodes

    X_cal, X_sel, y_cal, y_sel = train_test_split(
        X_val,
        y_val,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_val,
    )

    donnees = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "calibration": (X_cal, y_cal),
        "selection": (X_sel, y_sel),
        "test": (X_test, y_test),
    }

    print("\nRepartition des donnees :")

    for nom, (X_partie, y_partie) in donnees.items():
        print(f"{nom:15s} : {len(X_partie)} observations")

    # Verifier que les ensembles issus du Train
    # initial ne partagent pas les memes indices.

    assert set(X_train.index).isdisjoint(X_cal.index)
    assert set(X_train.index).isdisjoint(X_sel.index)
    assert set(X_cal.index).isdisjoint(X_sel.index)

    print("\nSeparation des indices verifiee.")

    return donnees


# ============================================================
# 3. CHARGEMENT DU MLP
# ============================================================

def charger_mlp():
    """
    Charger le pipeline deja entraine au sprint 5.
    Aucun nouvel entrainement du MLP.
    """

    if not FICHIER_MLP.exists():
        raise FileNotFoundError(
            f"Modele MLP introuvable : {FICHIER_MLP}"
        )

    pipeline = joblib.load(FICHIER_MLP)

    modele = pipeline.named_steps["apprendre"]

    print("\nMLP charge avec succes.")
    print("Architecture :", modele.hidden_layer_sizes)
    print("Classes :", pipeline.classes_)

    return pipeline


# ============================================================
# 4. ENTRAINEMENT DU RANDOM FOREST
# ============================================================

def entrainer_random_forest(X_train, y_train):
    """
    Reproduire le Random Forest avec la configuration
    utilisee dans les sprints precedents.
    """

    colonnes_chiffres = [
        colonne
        for colonne in X_train.columns
        if colonne not in COLONNES_MOTS
    ]

    # Reutiliser le pretraitement du sprint 4.
    preparation = preparer(colonnes_chiffres)

    modele = RandomForestClassifier(
        n_estimators=80,
        max_depth=20,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preparer", preparation),
        ("apprendre", modele),
    ])

    print("\nEntrainement du Random Forest...")

    debut = time.perf_counter()

    pipeline.fit(X_train, y_train)

    duree = time.perf_counter() - debut

    print("Entrainement termine.")
    print(f"Temps : {duree:.2f} secondes")

    # Sauvegarder le pretraitement et le modele ensemble.
    joblib.dump(pipeline, FICHIER_RF)

    print(f"Modele sauvegarde : {FICHIER_RF}")

    return pipeline


# ============================================================
# 5. VERIFICATION DES MODELES
# ============================================================

def verifier_modele(nom, pipeline, X_val, y_val):
    """
    Verifier les predictions et les probabilites
    avant de commencer SHAP et la calibration.
    """

    predictions = pipeline.predict(X_val)

    probabilites = pipeline.predict_proba(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0,
    )

    print("\n" + "-" * 60)
    print(nom)
    print("-" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")

    print("Classes :", pipeline.classes_)
    print("Dimensions des probabilites :", probabilites.shape)

    # Chaque ligne doit contenir une probabilite
    # pour chacune des six classes.

    assert probabilites.shape[1] == len(FAMILLES)

    assert set(pipeline.classes_) == set(FAMILLES)

    assert np.isfinite(probabilites).all()

    assert np.all(probabilites >= 0)

    assert np.all(probabilites <= 1)

    # La somme des probabilites doit etre egale a 1.

    sommes = probabilites.sum(axis=1)

    assert np.allclose(sommes, 1.0, atol=1e-6)

    print("Probabilites valides : OUI")

    # Afficher un exemple de prediction multiclasse.

    print("\nExemple de prediction :")

    print("Classe reelle :", y_val.iloc[0])
    print("Classe predite :", predictions[0])

    for classe, proba in zip(
        pipeline.classes_,
        probabilites[0],
    ):
        print(f"{classe:16s} : {proba * 100:.2f} %")




# ============================================================
# EXPLICABILITE GLOBALE AVEC SHAP
# ============================================================

def preparer_echantillons_shap(donnees):
    """
    Selectionner les donnees de reference et les
    observations a expliquer.

    La reference provient du Train.
    Les observations proviennent de la Selection.
    """

    X_train, y_train = donnees["train"]
    X_sel, y_sel = donnees["selection"]

    # Echantillonnage stratifie pour conserver
    # approximativement la distribution des classes.

    X_reference, _, _, _ = train_test_split(
        X_train,
        y_train,
        train_size=TAILLE_REFERENCE_SHAP,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    X_expliquer, _, y_expliquer, _ = train_test_split(
        X_sel,
        y_sel,
        train_size=TAILLE_ECHANTILLON_SHAP,
        random_state=RANDOM_STATE,
        stratify=y_sel,
    )

    print("\nEchantillons SHAP :")
    print("Reference :", len(X_reference))
    print("A expliquer :", len(X_expliquer))

    print("\nClasses des observations a expliquer :")
    print(y_expliquer.value_counts())

    return X_reference, X_expliquer, y_expliquer


def calculer_shap(
    nom,
    pipeline,
    X_reference,
    X_expliquer,
):
    """
    Calculer les contributions SHAP pour les
    six classes du modele.
    """

    # Recuperer les composants du pipeline.

    preparation = pipeline.named_steps["preparer"]
    modele = pipeline.named_steps["apprendre"]

    # Transformer les donnees avec le pretraitement
    # deja entraine. Ne pas utiliser fit_transform.

    reference = np.asarray(
        preparation.transform(X_reference),
        dtype=np.float32,
    )

    observations = np.asarray(
        preparation.transform(X_expliquer),
        dtype=np.float32,
    )

    # Recuperer les noms des caracteristiques
    # apres OneHotEncoder et StandardScaler.

    noms_features = (
        preparation.get_feature_names_out()
    )

    classes = pipeline.classes_

    print("\n" + "=" * 60)
    print("CALCUL SHAP :", nom)
    print("=" * 60)

    print("Dimensions :", observations.shape)

    debut = time.perf_counter()

    # --------------------------------------------------------
    # RANDOM FOREST : TreeExplainer
    # --------------------------------------------------------

    if isinstance(modele, RandomForestClassifier):

        explainer = shap.TreeExplainer(
            modele,
            data=reference,
            feature_perturbation="interventional",
            model_output="probability",
        )

        valeurs = explainer.shap_values(
            observations
        )

    # --------------------------------------------------------
    # MLP : KernelExplainer
    # --------------------------------------------------------

    else:

        np.random.seed(RANDOM_STATE)

        explainer = shap.KernelExplainer(
            modele.predict_proba,
            reference,
        )

        valeurs = explainer.shap_values(
            observations,
            nsamples=NSAMPLES_KERNEL,
            l1_reg="num_features(20)",
        )

    # Compatibilite avec les anciennes versions de SHAP.
    # Certaines versions retournent une liste par classe.

    if isinstance(valeurs, list):

        valeurs = np.stack(
            valeurs,
            axis=-1,
        )

    else:

        valeurs = np.asarray(valeurs)

    duree = time.perf_counter() - debut

    print(f"Temps SHAP : {duree:.2f} secondes")
    print("Dimensions SHAP :", valeurs.shape)

    # Format attendu :
    # observations x caracteristiques x classes

    forme_attendue = (
        len(X_expliquer),
        len(noms_features),
        len(classes),
    )

    if valeurs.shape != forme_attendue:

        raise ValueError(
            f"Dimensions SHAP inattendues : "
            f"{valeurs.shape}, "
            f"attendu : {forme_attendue}"
        )

    # Verifier la reconstruction additive.

    valeurs_base = np.asarray(
        explainer.expected_value
    )

    reconstruction = (
        valeurs.sum(axis=1) + valeurs_base
    )

    probabilites = modele.predict_proba(
        observations
    )

    erreur = np.max(
        np.abs(reconstruction - probabilites)
    )

    print(
        "Erreur maximale de reconstruction :",
        f"{erreur:.8f}",
    )

    if erreur > 1e-4:

        print(
            "Attention : verifier la precision "
            "des explications SHAP."
        )

    return {
        "valeurs": valeurs,
        "features": noms_features,
        "classes": classes,
        "observations": observations,
        "valeurs_base": valeurs_base,
    }


def sauvegarder_importance_globale(
    nom,
    resultat_shap,
):
    """
    Calculer et sauvegarder l'importance globale
    ainsi que l'importance par classe.
    """

    valeurs = resultat_shap["valeurs"]
    features = resultat_shap["features"]
    classes = resultat_shap["classes"]

    # Moyenne absolue sur les observations
    # et sur les classes.

    importance = np.abs(valeurs).mean(
        axis=(0, 2)
    )

    tableau = pd.DataFrame({
        "feature": features,
        "importance_shap": importance,
    })

    # Ajouter l'importance pour chaque classe.

    for indice, classe in enumerate(classes):

        tableau[classe] = np.abs(
            valeurs[:, :, indice]
        ).mean(axis=0)

    tableau = tableau.sort_values(
        "importance_shap",
        ascending=False,
    )

    # Sauvegarder toutes les caracteristiques.

    chemin_csv = (
        DOSSIER_SHAP /
        f"{nom}_importance_globale.csv"
    )

    tableau.to_csv(
        chemin_csv,
        index=False,
    )

    # Afficher les 15 caracteristiques principales.

    print("\nTop 15 des caracteristiques :", nom)

    print(
        tableau[
            ["feature", "importance_shap"]
        ].head(15).to_string(index=False)
    )

    # Generer le graphique global.

    top = tableau.head(15).sort_values(
        "importance_shap"
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        top["feature"],
        top["importance_shap"],
    )

    ax.set_xlabel("Moyenne des valeurs absolues SHAP")
    ax.set_title(f"Importance globale - {nom}")

    fig.tight_layout()

    fig.savefig(
        DOSSIER_SHAP /
        f"{nom}_importance_globale.png",
        dpi=150,
    )

    plt.close(fig)

    # Generer un graphique pour chaque classe.

    for classe in classes:

        top_classe = tableau.nlargest(
            10,
            classe,
        ).sort_values(classe)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            top_classe["feature"],
            top_classe[classe],
        )

        ax.set_xlabel("Importance SHAP moyenne")

        ax.set_title(
            f"{nom} - Classe {classe}"
        )

        fig.tight_layout()

        fig.savefig(
            DOSSIER_SHAP /
            f"{nom}_{classe}_importance.png",
            dpi=150,
        )

        plt.close(fig)

    # Sauvegarder les valeurs SHAP pour
    # pouvoir les reutiliser dans l'etape 6.4.

    np.savez_compressed(
        DOSSIER_SHAP / f"{nom}_valeurs_shap.npz",
        valeurs=valeurs,
        features=np.asarray(features, dtype=str),
        classes=np.asarray(classes, dtype=str),
        observations=resultat_shap["observations"],
        valeurs_base=resultat_shap["valeurs_base"],
    )

    print("\nResultats sauvegardes :", chemin_csv)

    return tableau


# ============================================================
# ETAPE 6.4 : EXPLICABILITE LOCALE AVEC SHAP
# ============================================================

def selectionner_cas_locaux(y_reel, predictions):
    """Selectionner un exemple de chaque situation disponible."""
    y_reel = np.asarray(y_reel)
    predictions = np.asarray(predictions)
    normal = y_reel == "Normal"
    predit_normal = predictions == "Normal"
    correct = predictions == y_reel
    conditions = {
        "vrai_negatif": normal & predit_normal,
        "vrai_positif": ~normal & correct,
        "faux_positif": normal & ~predit_normal,
        "faux_negatif": ~normal & predit_normal,
        "confusion_multiclasse": ~normal & ~predit_normal & ~correct,
    }
    cas = {}
    for nom, condition in conditions.items():
        indices = np.flatnonzero(condition)
        cas[nom] = int(indices[0]) if len(indices) else None
    return cas


def expliquer_predictions_locales(nom, pipeline, resultat_shap,
                                  X_expliquer, y_expliquer):
    """Expliquer la classe predite par le modele non calibre."""
    dossier = DOSSIER_SHAP_LOCAL / nom
    dossier.mkdir(parents=True, exist_ok=True)
    valeurs = resultat_shap["valeurs"]
    features = resultat_shap["features"]
    classes = resultat_shap["classes"]
    observations = resultat_shap["observations"]
    valeurs_base = resultat_shap["valeurs_base"]
    predictions = pipeline.predict(X_expliquer)
    probabilites = pipeline.predict_proba(X_expliquer)
    y_reel = np.asarray(y_expliquer)
    assert np.array_equal(classes, pipeline.classes_)
    cas = selectionner_cas_locaux(y_reel, predictions)
    rapport = []
    print("\n" + "=" * 60)
    print("EXPLICABILITE LOCALE :", nom)
    print("=" * 60)
    for situation, indice in cas.items():
        print("\nSituation :", situation)
        if indice is None:
            print("Aucun exemple dans cet echantillon.")
            rapport.append({"situation": situation, "statut": "absent"})
            continue
        classe_reelle = y_reel[indice]
        classe_predite = predictions[indice]
        indice_classe = int(np.flatnonzero(classes == classe_predite)[0])
        confiance = float(probabilites[indice, indice_classe])
        contributions = valeurs[indice, :, indice_classe]
        base = float(valeurs_base[indice_classe])
        reconstruction = float(base + contributions.sum())
        erreur = abs(reconstruction - confiance)
        print("Classe reelle :", classe_reelle)
        print("Classe predite :", classe_predite)
        print(f"Confiance : {confiance:.4%}")
        print(f"Valeur de reference : {base:.6f}")
        print(f"Reconstruction : {reconstruction:.6f}")
        print(f"Erreur : {erreur:.8f}")
        # Les valeurs affichees sont celles apres pretraitement.
        explication = shap.Explanation(
            values=contributions, base_values=base,
            data=observations[indice], feature_names=list(features),
        )
        plt.figure()
        shap.plots.waterfall(explication, max_display=12, show=False)
        fig = plt.gcf()
        fig.set_size_inches(12, 8)
        fig.suptitle(f"{nom} - {situation}\nReel : {classe_reelle} | Predit : {classe_predite}")
        fig.savefig(dossier / f"{situation}_waterfall.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        tableau = pd.DataFrame({
            "feature": features,
            "valeur_transformee": observations[indice],
            "contribution_shap": contributions,
            "importance_absolue": np.abs(contributions),
        }).sort_values("importance_absolue", ascending=False)
        tableau.to_csv(dossier / f"{situation}_contributions.csv", index=False)
        flux = X_expliquer.iloc[[indice]].copy()
        flux["classe_reelle"] = classe_reelle
        flux["classe_predite"] = classe_predite
        flux.to_csv(dossier / f"{situation}_flux.csv", index=False)
        print("\nTop 5 des contributions :")
        print(tableau[["feature", "contribution_shap"]].head(5).to_string(index=False))
        rapport.append({
            "situation": situation, "statut": "explique", "indice": indice,
            "classe_reelle": classe_reelle, "classe_predite": classe_predite,
            "confiance": confiance, "valeur_base": base,
            "reconstruction": reconstruction, "erreur_reconstruction": erreur,
        })
    rapport = pd.DataFrame(rapport)
    rapport.to_csv(dossier / "rapport_local.csv", index=False)
    print("\nExplications locales sauvegardees :", dossier)
    return rapport


# ============================================================
# 6. PROGRAMME PRINCIPAL
# ============================================================

# ============================================================
# ETAPES 6.5 A 6.8 : CALIBRATION ET EVALUATION
# ============================================================

def mesurer_calibration(modele, X, y):
    """Mesures multiclasses et calibration de la confiance maximale."""
    classes = np.asarray(modele.classes_)
    p = modele.predict_proba(X)
    y = np.asarray(y)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
    pred = classes[p.argmax(axis=1)]
    confiance = p.max(axis=1)
    correct = pred == y
    cible = (y[:, None] == classes[None, :]).astype(float)
    # ECE : 15 intervalles de confiance, dernier intervalle inclusif.
    groupes = np.minimum((confiance * 15).astype(int), 14)
    lignes = []
    ece = 0.0
    for i in range(15):
        masque = groupes == i
        n = int(masque.sum())
        if n:
            c = float(confiance[masque].mean())
            a = float(correct[masque].mean())
            ece += n / len(y) * abs(c - a)
            lignes.append({'intervalle': i, 'nombre': n,
                           'confiance': c, 'accuracy': a})
    normal = y == 'Normal'
    attaque = ~normal
    mesures = {
        'accuracy': float(correct.mean()),
        'macro_f1': f1_score(y, pred, average='macro', zero_division=0),
        'fpr': float((pred[normal] != 'Normal').mean()),
        'fnr': float((pred[attaque] == 'Normal').mean()),
        'ece': ece,
        # Brier multiclasses non divise par le nombre de classes.
        'brier': float(np.square(p - cible).sum(axis=1).mean()),
        'log_loss': log_loss(y, p, labels=classes),
    }
    return mesures, pd.DataFrame(lignes)


def calibrer_et_comparer(nom, pipeline, donnees):
    """Ajuster sur calibration, choisir sur selection, evaluer sur test."""
    dossier = DOSSIER_RESULTATS / 'calibration'
    dossier.mkdir(parents=True, exist_ok=True)
    X_cal, y_cal = donnees['calibration']
    X_sel, y_sel = donnees['selection']
    X_test, y_test = donnees['test']
    candidats = {'initial': pipeline}
    for methode in ('sigmoid', 'isotonic'):
        print(f'Calibration {nom} : {methode}')
        # FrozenEstimator empeche le reentrainement du pipeline initial.
        calibre = CalibratedClassifierCV(FrozenEstimator(pipeline), method=methode)
        calibre.fit(X_cal, y_cal)
        candidats[methode] = calibre
    lignes = []
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], '--', label='Calibration parfaite')
    for methode, modele in candidats.items():
        mesures, courbe = mesurer_calibration(modele, X_sel, y_sel)
        lignes.append({'modele': nom, 'methode': methode, 'ensemble': 'selection', **mesures})
        courbe.to_csv(dossier / f'{nom}_{methode}_fiabilite.csv', index=False)
        ax.plot(courbe['confiance'], courbe['accuracy'], marker='o', label=methode)
    ax.set(xlabel='Confiance moyenne', ylabel='Proportion correcte',
           title=f'Calibration sur selection - {nom}', xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(dossier / f'{nom}_fiabilite.png', dpi=150)
    plt.close(fig)
    # Critere fixe : minimiser la Log Loss sur selection uniquement.
    meilleur = min(lignes, key=lambda ligne: ligne['log_loss'])['methode']
    final = candidats[meilleur]
    print(f'Methode retenue pour {nom} : {meilleur}')
    # Comparer uniquement le modele initial et le modele retenu sur test.
    for methode in dict.fromkeys(['initial', meilleur]):
        mesures, _ = mesurer_calibration(candidats[methode], X_test, y_test)
        lignes.append({'modele': nom, 'methode': methode, 'ensemble': 'test', **mesures})
    chemin = DOSSIER_MODELES / f'{nom}_calibration_finale.joblib'
    joblib.dump(final, chemin)
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(dossier / f'{nom}_comparaison.csv', index=False)
    print(tableau.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print('Modele final sauvegarde :', chemin)
    return tableau, {'modele': nom, 'methode': meilleur, 'fichier': str(chemin)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-seule", action="store_true", help="Conserver les resultats SHAP existants")
    args = parser.parse_args()

    print("=" * 60)
    print("SPRINT 6 - EXPLICABILITE ET CALIBRATION")
    print("ETAPES 6.2 A 6.8 - SHAP ET CALIBRATION")
    print("=" * 60)

    DOSSIER_MODELES.mkdir(
        parents=True,
        exist_ok=True,
    )

    DOSSIER_RESULTATS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Etape 1 : preparation des donnees.

    donnees = preparer_donnees()

    X_train, y_train = donnees["train"]
    X_val, y_val = donnees["validation"]

    # Etape 2 : charger le MLP existant.

    mlp = charger_mlp()

    # Etape 3 : charger ou entrainer le Random Forest.

    if FICHIER_RF.exists():
        rf = joblib.load(FICHIER_RF)
        print("\nRandom Forest charge avec succes.")
    else:
        rf = entrainer_random_forest(X_train, y_train)
    # Etape 4 : verifier les deux modeles.

    verifier_modele(
        "MLP - Validation",
        mlp,
        X_val,
        y_val,
    )

    verifier_modele(
        "Random Forest - Validation",
        rf,
        X_val,
        y_val,
    )
    # ========================================================
    # ETAPE 6.3 : EXPLICABILITE GLOBALE
    # ========================================================

    if not args.calibration_seule:
        DOSSIER_SHAP.mkdir(
            parents=True,
            exist_ok=True,
        )

        X_reference, X_expliquer, y_expliquer = (
            preparer_echantillons_shap(donnees)
        )

        # Sauvegarder les flux expliques et leurs classes.

        echantillon = X_expliquer.copy()
        echantillon["classe_reelle"] = y_expliquer

        echantillon.to_csv(
            DOSSIER_SHAP / "echantillon_explique.csv",
            index=False,
        )

        # SHAP pour le Random Forest.

        shap_rf = calculer_shap(
            "random_forest",
            rf,
            X_reference,
            X_expliquer,
        )

        importance_rf = sauvegarder_importance_globale(
            "random_forest",
            shap_rf,
        )

        # SHAP pour le MLP.

        shap_mlp = calculer_shap(
            "mlp",
            mlp,
            X_reference,
            X_expliquer,
        )

        importance_mlp = sauvegarder_importance_globale(
            "mlp",
            shap_mlp,
        )

        print("\nEtape 6.3 terminee.")

        # ETAPE 6.4 : reutiliser les contributions globales.
        rapport_local_rf = expliquer_predictions_locales(
            "random_forest", rf, shap_rf, X_expliquer, y_expliquer,
        )
        rapport_local_mlp = expliquer_predictions_locales(
            "mlp", mlp, shap_mlp, X_expliquer, y_expliquer,
        )
        print("\nEtape 6.4 terminee.")
    else:
        print("SHAP conserve : aucun nouveau calcul.")
    print("\n" + "=" * 60)
    tableau_rf, choix_rf = calibrer_et_comparer("random_forest", rf, donnees)
    tableau_mlp, choix_mlp = calibrer_et_comparer("mlp", mlp, donnees)
    dossier = DOSSIER_RESULTATS / "calibration"
    pd.concat([tableau_rf, tableau_mlp], ignore_index=True).to_csv(
        dossier / "comparaison_finale.csv", index=False)
    pd.DataFrame([choix_rf, choix_mlp]).to_csv(
        dossier / "modeles_retenus.csv", index=False)
    print("SPRINT 6 TERMINE - SHAP ET CALIBRATION")
    print("Note : validation deja utilisee au sprint 5 ; test deja consulte.")
    print("SHAP explique les modeles initiaux, pas les sorties calibrees.")
    print("=" * 60)


if __name__ == "__main__":
    main()
