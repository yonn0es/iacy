"""
Etape 1 — Choisir les classes d'attaques.

Une "classe" est juste un nom de famille.
Chaque ligne du tableau UNSW-NB15 decrit UN flux reseau
(une connexion resumee en chiffres) et porte un nom :
Normal, DoS, Exploits, etc.

On ne garde pas les 10 noms. On garde seulement les familles
qui ont beaucoup d'exemples. Un programme n'apprend pas bien
une attaque qu'il voit presque jamais.

Les comptes ci-dessous sont ceux du fichier d'entrainement officiel
(175 341 lignes). A l'etape 2, on les revérifiera en ouvrant le fichier.
"""

# Familles gardees : assez d'exemples pour apprendre.
CLASSES_GARDEES = {
    "Normal": {
        "exemples_train": 56000,
        "cest_une_attaque": False,
        "en_simple": "Trafic ordinaire. Rien de suspect.",
    },
    "Generic": {
        "exemples_train": 40000,
        "cest_une_attaque": True,
        "en_simple": "Attaque generale, souvent contre une faille deja connue.",
    },
    "Exploits": {
        "exemples_train": 33393,
        "cest_une_attaque": True,
        "en_simple": "Quelqu'un utilise une faille pour entrer dans un systeme.",
    },
    "Fuzzers": {
        "exemples_train": 18184,
        "cest_une_attaque": True,
        "en_simple": "On envoie des donnees bizarres pour faire planter un programme.",
    },
    "DoS": {
        "exemples_train": 12264,
        "cest_une_attaque": True,
        "en_simple": "On noie un service de requetes pour le bloquer.",
    },
    "Reconnaissance": {
        "exemples_train": 10491,
        "cest_une_attaque": True,
        "en_simple": "On espionne le reseau (par exemple un scan de ports) avant d'attaquer.",
    },
}

# Familles ecartees : trop peu d'exemples.
CLASSES_ECARTEES = {
    "Analysis": {
        "exemples_train": 2000,
        "pourquoi": "Peu d'exemples. Le programme se tromperait souvent.",
    },
    "Backdoor": {
        "exemples_train": 1746,
        "pourquoi": "Peu d'exemples. Une porte derobee est rare dans ce tableau.",
    },
    "Shellcode": {
        "exemples_train": 1133,
        "pourquoi": "Peu d'exemples. Difficile a distinguer des autres attaques.",
    },
    "Worms": {
        "exemples_train": 130,
        "pourquoi": "Presque aucune ligne. 130 exemples, c'est trop peu pour apprendre.",
    },
}


def afficher():
    print("=== Etape 1 : classes choisies ===")
    print()
    print("On garde 6 familles :")
    for nom, info in CLASSES_GARDEES.items():
        genre = "trafic normal" if not info["cest_une_attaque"] else "attaque"
        print(f"  - {nom} ({genre}, {info['exemples_train']} exemples)")
        print(f"      {info['en_simple']}")
    print()
    print("On ecarte 4 familles :")
    for nom, info in CLASSES_ECARTEES.items():
        print(f"  - {nom} ({info['exemples_train']} exemples)")
        print(f"      {info['pourquoi']}")
    print()
    print("Limite a dire au rapport :")
    print("  Le programme ne reconnait pas Analysis, Backdoor, Shellcode ni Worms.")
    print("  Si une de ces attaques arrive, il la classera dans une autre famille.")


if __name__ == "__main__":
    afficher()
