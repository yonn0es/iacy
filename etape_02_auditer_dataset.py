"""
Etape 2 — Ouvrir le tableau, le verifier, puis le separer.

Deux fichiers officiels UNSW-NB15 :
- entrainement : les lignes pour apprendre (le cahier d'exercices)
- test         : les lignes pour l'examen. On ne les utilise pas pour apprendre.

pandas est l'outil Python qui lit un grand tableau.
"""

from pathlib import Path

import pandas as pd

from etape_01_choisir_classes import CLASSES_ECARTEES, CLASSES_GARDEES

DOSSIER = Path("data")
FICHIER_APPRENTISSAGE = DOSSIER / "UNSW_NB15_training-set.csv"
FICHIER_EXAMEN = DOSSIER / "UNSW_NB15_testing-set.csv"
FICHIER_APPRENTISSAGE_PROPRE = DOSSIER / "entrainement_6_classes.csv"
FICHIER_EXAMEN_PROPRE = DOSSIER / "examen_6_classes.csv"

# 45 colonnes, dans l'ordre du fichier officiel.
# Le fichier telecharge n'a pas de ligne de titres : on les ajoute nous-memes.
COLONNES = [
    "id", "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes", "rate",
    "sttl", "dttl", "sload", "dload", "sloss", "dloss",
    "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin",
    "tcprtt", "synack", "ackdat", "smean", "dmean",
    "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd",
    "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
    "attack_cat", "label",
]

# Quelques colonnes, expliquees avec des mots simples.
# Les autres colonnes sont d'autres chiffres du meme genre.
EXPLICATIONS = {
    "id": "numero de la ligne. Ce n'est pas une info reseau.",
    "dur": "duree du flux, en secondes.",
    "proto": "protocole : tcp, udp, etc.",
    "service": "service : http, dns, ou - si on ne sait pas.",
    "spkts": "nombre de paquets envoyes par la source.",
    "sbytes": "nombre d'octets envoyes par la source.",
    "attack_cat": "le nom de la famille (Normal, DoS, ...).",
    "label": "0 = trafic normal, 1 = attaque.",
}


def charger(chemin):
    """Lit un fichier officiel. Les colonnes sont separees par une tabulation."""
    tableau = pd.read_csv(chemin, sep="\t", header=None, names=COLONNES)
    tableau["attack_cat"] = tableau["attack_cat"].astype(str).str.strip()
    return tableau


def afficher_familles(tableau, prevu=None):
    comptes = tableau["attack_cat"].value_counts()
    for nom, nombre in comptes.items():
        if not prevu:
            print(f"  {nom:16} {int(nombre):7}")
            continue
        attendu = prevu.get(nom)
        if attendu == int(nombre):
            detail = "confirme"
        else:
            detail = f"etape 1 disait {attendu}"
        print(f"  {nom:16} {int(nombre):7}   {detail}")


def enlever_doublons(tableau):
    """Deux lignes sont le meme flux si tous les chiffres sont egaux, sauf id."""
    colonnes_flux = [c for c in tableau.columns if c != "id"]
    return tableau.drop_duplicates(subset=colonnes_flux)


def lignes_deja_vues(examen, apprentissage):
    """Lignes d'examen identiques a une ligne deja presente dans l'apprentissage."""
    colonnes_flux = [c for c in apprentissage.columns if c != "id"]
    deja_vues = apprentissage[colonnes_flux].drop_duplicates()
    return examen.merge(deja_vues, on=colonnes_flux, how="inner")


def main():
    print("=== Etape 2 : ouvrir le tableau et le separer ===")
    print()
    apprentissage = charger(FICHIER_APPRENTISSAGE)
    examen = charger(FICHIER_EXAMEN)

    if len(apprentissage) < len(examen):
        raise SystemExit(
            "Le fichier d'apprentissage doit etre le plus grand. Les noms sont peut-etre inverses."
        )

    print(f"Fichier pour apprendre : {len(apprentissage)} lignes, {apprentissage.shape[1]} colonnes")
    print(f"Fichier examen         : {len(examen)} lignes, {examen.shape[1]} colonnes")
    print()
    print("Quelques colonnes :")
    for nom, phrase in EXPLICATIONS.items():
        print(f"  {nom:12} {phrase}")
    print(f"  ... et {len(COLONNES) - len(EXPLICATIONS)} autres colonnes de chiffres.")
    print()

    exemple = apprentissage.iloc[0]
    print("Exemple, premiere ligne du fichier pour apprendre :")
    print(f"  duree = {exemple['dur']} seconde")
    print(f"  protocole = {exemple['proto']}")
    print(f"  service = {exemple['service']}")
    print(f"  paquets envoyes = {exemple['spkts']}")
    print(f"  famille = {exemple['attack_cat']}")
    print()

    print("Familles dans le fichier pour apprendre :")
    prevu_train = {nom: info["exemples_train"] for nom, info in CLASSES_GARDEES.items()}
    prevu_train.update({nom: info["exemples_train"] for nom, info in CLASSES_ECARTEES.items()})
    afficher_familles(apprentissage, prevu_train)
    print()
    print("Familles dans l'examen (ces chiffres n'etaient pas dans l'etape 1) :")
    afficher_familles(examen)
    print()

    cases_vides = int(apprentissage.isna().sum().sum() + examen.isna().sum().sum())
    print(f"Cases vides dans les deux fichiers : {cases_vides}")

    service_inconnu = int((apprentissage["service"] == "-").sum())
    print(f"Lignes d'apprentissage avec service inconnu ('-') : {service_inconnu}")
    print("  Le '-' veut dire : on ne connait pas le service. On garde la ligne.")
    print()

    normal_mal_marque = int(((apprentissage["attack_cat"] == "Normal") & (apprentissage["label"] != 0)).sum())
    attaque_mal_marquee = int(((apprentissage["attack_cat"] != "Normal") & (apprentissage["label"] != 1)).sum())
    print(f"Noms en desaccord avec label (0 ou 1) : {normal_mal_marque + attaque_mal_marquee}")
    print()

    gardes = list(CLASSES_GARDEES)
    apprentissage_6 = apprentissage[apprentissage["attack_cat"].isin(gardes)].copy()
    examen_6 = examen[examen["attack_cat"].isin(gardes)].copy()
    print("On enleve les 4 familles rares (Analysis, Backdoor, Shellcode, Worms).")
    print(f"  Apprentissage : {len(apprentissage)} -> {len(apprentissage_6)} lignes")
    print(f"  Examen        : {len(examen)} -> {len(examen_6)} lignes")
    print()

    doublons_apprentissage = int(apprentissage_6.duplicated(subset=[c for c in COLONNES if c != "id"]).sum())
    doublons_examen = int(examen_6.duplicated(subset=[c for c in COLONNES if c != "id"]).sum())
    print("Doublons : la meme fiche copiee plusieurs fois (on ignore le numero id).")
    print(f"  Copies en trop dans l'apprentissage : {doublons_apprentissage}")
    print(f"  Copies en trop dans l'examen        : {doublons_examen}")

    apprentissage_6 = enlever_doublons(apprentissage_6)
    fuite = lignes_deja_vues(examen_6, apprentissage_6)
    print(f"  Lignes d'examen deja vues dans l'apprentissage : {len(fuite)}")
    print("  Une fuite, c'est une question d'examen deja presente dans les exercices.")
    print()

    # On retire de l'examen les lignes deja vues, puis les copies restantes.
    if len(fuite):
        colonnes_flux = [c for c in COLONNES if c != "id"]
        cles_vues = set(map(tuple, apprentissage_6[colonnes_flux].drop_duplicates().to_numpy()))
        garder = []
        for ligne in examen_6[colonnes_flux].itertuples(index=False, name=None):
            garder.append(ligne not in cles_vues)
        examen_6 = examen_6[garder].copy()

    examen_6 = enlever_doublons(examen_6)

    print("Fichiers propres (6 familles, sans copie, sans question deja vue) :")
    print(f"  Apprentissage : {len(apprentissage_6)} lignes  ->  {FICHIER_APPRENTISSAGE_PROPRE}")
    print(f"  Examen        : {len(examen_6)} lignes  ->  {FICHIER_EXAMEN_PROPRE}")
    print()
    print("Familles gardees dans l'apprentissage propre :")
    for nom in gardes:
        nombre = int((apprentissage_6["attack_cat"] == nom).sum())
        print(f"  {nom:16} {nombre:7}")

    colonnes_a_sauver = [c for c in COLONNES if c != "id"]
    apprentissage_6[colonnes_a_sauver].to_csv(FICHIER_APPRENTISSAGE_PROPRE, index=False)
    examen_6[colonnes_a_sauver].to_csv(FICHIER_EXAMEN_PROPRE, index=False)
    print()
    print("Le numero id n'est pas sauve : c'est juste un numero de ligne.")


if __name__ == "__main__":
    main()
