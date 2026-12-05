"""
Etape 3 — Premier modele, le plus simple : la regression logistique.

Recette :
1. On lit le cahier d'exercices et l'examen.
2. On cache la reponse (attack_cat) et aussi label, qui tricherait.
3. On transforme les mots (tcp, http, ...) en chiffres.
4. On met tous les chiffres a la meme echelle.
5. Le modele apprend sur les exercices seulement.
6. On le note sur l'examen.
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from etape_01_choisir_classes import CLASSES_GARDEES

DOSSIER = Path("data")
FICHIER_APPRENTISSAGE = DOSSIER / "entrainement_6_classes.csv"
FICHIER_EXAMEN = DOSSIER / "examen_6_classes.csv"

COLONNES_MOTS = ["proto", "service", "state"]
COLONNE_REPONSE = "attack_cat"
# label vaut deja 0 ou 1. Le donner au modele serait de la triche.
COLONNES_CACHEES = ["attack_cat", "label"]

FAMILLES = list(CLASSES_GARDEES)


def separer_indices_et_reponse(tableau):
    reponse = tableau[COLONNE_REPONSE]
    indices = tableau.drop(columns=COLONNES_CACHEES)
    return indices, reponse


def faire_la_recette(colonnes_chiffres):
    preparation = ColumnTransformer(
        transformers=[
            (
                "mots",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                COLONNES_MOTS,
            ),
            ("chiffres", StandardScaler(), colonnes_chiffres),
        ]
    )
    # max_iter = nombre de tours pour ajuster les notes.
    # On s'arrete aussi quand les notes ne bougent presque plus (tol).
    modele = LogisticRegression(max_iter=2000, tol=1e-3, class_weight="balanced")
    return Pipeline(
        steps=[
            ("preparer", preparation),
            ("apprendre", modele),
        ]
    )


def sur_100(valeur):
    return f"{valeur * 100:.1f} sur 100"


def main():
    print("=== Etape 3 : premier modele (regression logistique) ===")
    print()
    apprentissage = pd.read_csv(FICHIER_APPRENTISSAGE)
    examen = pd.read_csv(FICHIER_EXAMEN)

    x_apprentissage, y_apprentissage = separer_indices_et_reponse(apprentissage)
    x_examen, y_examen = separer_indices_et_reponse(examen)

    colonnes_chiffres = [c for c in x_apprentissage.columns if c not in COLONNES_MOTS]
    print(f"Lignes pour apprendre : {len(apprentissage)}")
    print(f"Lignes d'examen       : {len(examen)}")
    print(f"Indices donnes au modele : {len(colonnes_chiffres)} colonnes de chiffres + {len(COLONNES_MOTS)} colonnes de mots")
    print("Colonnes cachees : attack_cat (la reponse) et label (0 ou 1, ce serait tricher).")
    print()
    print("On demande au modele de faire autant attention a chaque famille,")
    print("parce que Normal a beaucoup plus de lignes que DoS.")
    print()

    recette = faire_la_recette(colonnes_chiffres)

    print("Apprentissage en cours...")
    debut = time.perf_counter()
    recette.fit(x_apprentissage, y_apprentissage)
    duree_apprentissage = time.perf_counter() - debut
    print(f"Temps pour apprendre : {duree_apprentissage:.1f} secondes")

    debut = time.perf_counter()
    predictions = recette.predict(x_examen)
    duree_examen = time.perf_counter() - debut
    print(f"Temps pour repondre a tout l'examen : {duree_examen:.2f} secondes")
    print()

    bonnes = accuracy_score(y_examen, predictions)
    note_familles = f1_score(y_examen, predictions, labels=FAMILLES, average="macro")
    rappels = recall_score(y_examen, predictions, labels=FAMILLES, average=None)

    print(f"Bonnes reponses : {sur_100(bonnes)}")
    print(f"Note egale pour chaque famille (macro-F1) : {note_familles:.2f}  (1 = parfait)")
    print()
    print("Pour 100 lignes vraiment de cette famille, combien sont retrouvees :")
    for nom, rappel in zip(FAMILLES, rappels):
        print(f"  {nom:16} {sur_100(rappel)}")
    print()

    vrais_normaux = y_examen.to_numpy() == "Normal"
    fausses_alertes = (predictions[vrais_normaux] != "Normal").mean()
    vraies_attaques = y_examen.to_numpy() != "Normal"
    attaques_ratees = (predictions[vraies_attaques] == "Normal").mean()
    print(f"Fausses alertes : {sur_100(fausses_alertes)} lignes Normal sont dites 'attaque'")
    print(f"Attaques ratees : {sur_100(attaques_ratees)} vraies attaques sont dites 'Normal'")
    print()

    print("Quand la ligne est vraiment un DoS, le programme repond :")
    vrais_dos = y_examen.to_numpy() == "DoS"
    for nom, nombre in pd.Series(predictions[vrais_dos]).value_counts().items():
        print(f"  {nom:16} {int(nombre)} fois")
    print()

    print("Les 3 premieres lignes de l'examen :")
    for numero, (vrai, dit) in enumerate(zip(y_examen, predictions), start=2):
        verdict = "bonne reponse" if vrai == dit else "erreur"
        print(f"  ligne {numero} : c'est {vrai}, le programme dit {dit}  ({verdict})")
        if numero == 4:
            break


if __name__ == "__main__":
    main()
