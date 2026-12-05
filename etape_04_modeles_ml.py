"""
Etape 4 — Deux autres modeles, compares a celui de l'etape 3.

1. Foret d'arbres (Random Forest)
   Chaque arbre pose des questions (duree longue ? protocole tcp ?).
   A la fin, l'arbre donne un nom de famille.
   80 arbres votent. Le nom qui a le plus de votes gagne.

2. Foret d'isolation (Isolation Forest)
   Elle n'apprend que les lignes Normal.
   Une ligne trop differente du normal est appelee "attaque".
   Elle ne sait pas dire DoS, Exploits, etc.

Le sujet demande XGBoost ou une foret d'arbres. On prend la foret d'arbres :
le vote est simple a comprendre, et l'outil est deja installe.
"""

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from etape_03_baseline import (
    COLONNES_MOTS,
    FAMILLES,
    FICHIER_APPRENTISSAGE,
    FICHIER_EXAMEN,
    faire_la_recette,
    separer_indices_et_reponse,
    sur_100,
)


def preparer(colonnes_chiffres):
    """Memes transformations qu'a l'etape 3 : mots en chiffres, puis meme echelle."""
    return ColumnTransformer(
        transformers=[
            (
                "mots",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                COLONNES_MOTS,
            ),
            ("chiffres", StandardScaler(), colonnes_chiffres),
        ]
    )


def mesurer_familles(y_vrai, y_pred):
    y_vrai = np.asarray(y_vrai)
    return {
        "bonnes": accuracy_score(y_vrai, y_pred),
        "macro_f1": f1_score(y_vrai, y_pred, labels=FAMILLES, average="macro"),
        "rappels": dict(zip(FAMILLES, recall_score(y_vrai, y_pred, labels=FAMILLES, average=None))),
        "fausses_alertes": (y_pred[y_vrai == "Normal"] != "Normal").mean(),
        "attaques_ratees": (y_pred[y_vrai != "Normal"] == "Normal").mean(),
    }


def mesurer_normal_ou_attaque(y_vrai, predit_attaque):
    """predit_attaque vaut True quand le modele dit : ce n'est pas Normal."""
    y_vrai = np.asarray(y_vrai)
    vrai_normal = y_vrai == "Normal"
    vraie_attaque = ~vrai_normal
    predit_attaque = np.asarray(predit_attaque)
    justes = (vrai_normal & ~predit_attaque) | (vraie_attaque & predit_attaque)
    return {
        "bonnes_binaires": justes.mean(),
        "fausses_alertes": predit_attaque[vrai_normal].mean(),
        "attaques_ratees": (~predit_attaque)[vraie_attaque].mean(),
    }


def afficher_familles(titre, mesures):
    print(f"--- {titre} ---")
    print(f"Bonnes reponses (le bon nom) : {sur_100(mesures['bonnes'])}")
    print(f"macro-F1                      : {mesures['macro_f1']:.2f}  (1 = parfait)")
    print("Retrouvees sur 100 vraies lignes :")
    for nom in FAMILLES:
        print(f"  {nom:16} {sur_100(mesures['rappels'][nom])}")
    print(f"Fausses alertes : {sur_100(mesures['fausses_alertes'])} Normal dites attaque")
    print(f"Attaques ratees : {sur_100(mesures['attaques_ratees'])} attaques dites Normal")
    print()


def apprendre_et_predire(recette, x_apprentissage, y_apprentissage, x_examen):
    debut = time.perf_counter()
    recette.fit(x_apprentissage, y_apprentissage)
    duree_apprentissage = time.perf_counter() - debut
    debut = time.perf_counter()
    predictions = recette.predict(x_examen)
    duree_examen = time.perf_counter() - debut
    print(f"Temps pour apprendre : {duree_apprentissage:.1f} secondes")
    print(f"Temps pour repondre a l'examen : {duree_examen:.2f} secondes")
    return predictions


def main():
    print("=== Etape 4 : foret d'arbres et detection d'anomalies ===")
    print()
    apprentissage = pd.read_csv(FICHIER_APPRENTISSAGE)
    examen = pd.read_csv(FICHIER_EXAMEN)
    x_apprentissage, y_apprentissage = separer_indices_et_reponse(apprentissage)
    x_examen, y_examen = separer_indices_et_reponse(examen)
    colonnes_chiffres = [c for c in x_apprentissage.columns if c not in COLONNES_MOTS]

    print("Meme examen que l'etape 3. Meme colonnes cachees : attack_cat et label.")
    print()

    print("1) Regression logistique (rappel de l'etape 3)")
    predictions_logistique = apprendre_et_predire(
        faire_la_recette(colonnes_chiffres),
        x_apprentissage,
        y_apprentissage,
        x_examen,
    )
    logistique = mesurer_familles(y_examen, predictions_logistique)
    afficher_familles("Regression logistique", logistique)

    print("2) Foret de 80 arbres. Chaque arbre vote pour un nom.")
    foret = Pipeline(
        steps=[
            ("preparer", preparer(colonnes_chiffres)),
            (
                "apprendre",
                RandomForestClassifier(
                    n_estimators=80,
                    max_depth=20,
                    class_weight="balanced_subsample",
                    random_state=0,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    predictions_foret = apprendre_et_predire(foret, x_apprentissage, y_apprentissage, x_examen)
    mesures_foret = mesurer_familles(y_examen, predictions_foret)
    afficher_familles("Foret d'arbres", mesures_foret)

    print("Quand la ligne est vraiment un DoS, la foret repond :")
    vrais_dos = y_examen.to_numpy() == "DoS"
    for nom, nombre in pd.Series(predictions_foret[vrais_dos]).value_counts().items():
        print(f"  {nom:16} {int(nombre)} fois")
    print()

    print("3) Foret d'isolation : elle n'apprend que les lignes Normal.")
    print("   On accepte qu'environ 1 ligne normale sur 100 soit un peu bizarre.")
    print("   Plus bizarre que ca, elle dit attaque, sans donner de nom.")
    preparation = preparer(colonnes_chiffres)
    debut = time.perf_counter()
    x_apprentissage_pret = preparation.fit_transform(x_apprentissage)
    lignes_normales = y_apprentissage.to_numpy() == "Normal"
    isolation = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=0,
        n_jobs=-1,
    )
    isolation.fit(x_apprentissage_pret[lignes_normales])
    duree_apprentissage = time.perf_counter() - debut
    debut = time.perf_counter()
    # -1 = bizarre = attaque, 1 = ressemble au normal
    predit_attaque = isolation.predict(preparation.transform(x_examen)) == -1
    duree_examen = time.perf_counter() - debut
    print(f"Temps pour apprendre : {duree_apprentissage:.1f} secondes")
    print(f"Temps pour repondre a l'examen : {duree_examen:.2f} secondes")
    isolation_mesures = mesurer_normal_ou_attaque(y_examen, predit_attaque)
    print(f"Bonnes reponses (seulement Normal ou attaque) : {sur_100(isolation_mesures['bonnes_binaires'])}")
    print(f"Fausses alertes : {sur_100(isolation_mesures['fausses_alertes'])} Normal dites attaque")
    print(f"Attaques ratees : {sur_100(isolation_mesures['attaques_ratees'])} attaques dites Normal")
    print("Pas de macro-F1 : elle ne choisit pas entre DoS, Exploits, Fuzzers, etc.")
    print()

    logistique_binaire = mesurer_normal_ou_attaque(
        y_examen, predictions_logistique != "Normal"
    )
    foret_binaire = mesurer_normal_ou_attaque(y_examen, predictions_foret != "Normal")

    print("=== Comparaison : trouver le bon nom ===")
    print(f"  Logistique   {sur_100(logistique['bonnes'])}   macro-F1 {logistique['macro_f1']:.2f}")
    print(f"  Foret        {sur_100(mesures_foret['bonnes'])}   macro-F1 {mesures_foret['macro_f1']:.2f}")
    print("  Isolation    ne donne pas de nom")
    print()
    print("=== Comparaison : seulement Normal ou attaque ===")
    print(f"  Logistique   justes {sur_100(logistique_binaire['bonnes_binaires'])}   fausses alertes {sur_100(logistique_binaire['fausses_alertes'])}   attaques ratees {sur_100(logistique_binaire['attaques_ratees'])}")
    print(f"  Foret        justes {sur_100(foret_binaire['bonnes_binaires'])}   fausses alertes {sur_100(foret_binaire['fausses_alertes'])}   attaques ratees {sur_100(foret_binaire['attaques_ratees'])}")
    print(f"  Isolation    justes {sur_100(isolation_mesures['bonnes_binaires'])}   fausses alertes {sur_100(isolation_mesures['fausses_alertes'])}   attaques ratees {sur_100(isolation_mesures['attaques_ratees'])}")


if __name__ == "__main__":
    main()
