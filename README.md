# Sentinel-XDR

Had l-fichier maktoub b Darija bach l-binôme yfhhem chno tdar f had l-projet, étape b étape, bla ma yqra l-code kamel.

L-projet smitou **Sentinel-XDR**. L-hadaf howa program kayqra tableau dyal trafic réseau, w kaygoul l kol ligne: hadchi **Normal**, wla smiya dyal l-attaque.

L-tableau officiel smitou **UNSW-NB15**. Kol ligne hiya fiche dyal wahed l-flux (connexion mlakhsa f arqam): chhal d-durée, chhal d-paquets, protocole, etc. Machi vidéo dyal réseau.

L-code maktoub b Python. Kol étape 3ndha fichier wahdha, w l-prints dyalha b français simple, hit l-script kayt-runna f terminal Windows.

## Chno tqder t-runner daba

Khasek Python, w had les bibliothèques:

```powershell
pip install pandas scikit-learn
```

Men dossier `IACY`:

```powershell
python etape_01_choisir_classes.py
python etape_02_auditer_dataset.py
python etape_03_baseline.py
python etape_04_modeles_ml.py
```

L-étape 2 katkhdem ghi ila kanet les fichiers officielles f `data/`. Rahom deja hna. L-étape 3 w 4 kayqraw les fichiers li t-nettafw: `data/entrainement_6_classes.csv` w `data/examen_6_classes.csv`.

## L-fikra l-3amma

3ndna **jouj fichiers**, bhal l-madrasa:

| Fichier | Chno howa | Chhal d-lignes |
|---|---|---:|
| Fichier d'apprentissage | les exercices. L-model kayt3ellem menhom | 175 341 |
| Fichier d'examen | l-imtihan. Ma nsta3mlouhch bach nt3ellmu | 82 332 |

`attack_cat` hiya **l-jawab** (smiya dyal l-famille). `label` hiya 0 ila Normal, w 1 ila attaque. Had jouj colonnes **ma kan3tiwhomch** l-model, 7it ila 3tinah `label` ghayghelesh (déjà 3endo l-hal).

## Étape 1 — chmen families khlina

L-fichier: `etape_01_choisir_classes.py`

UNSW-NB15 fih **10 smiyat**. Model mayt3ellemch attaque ila chafha qtla. "Exemple" 3ndna = **wahed l-ligne** f tableau.

Khlina 6 families li fihom bzzaf d-lignes f fichier d'apprentissage:

| Famille | Lignes | B Darija |
|---|---:|---|
| Normal | 56 000 | trafic 3adi, walo |
| Generic | 40 000 | attaque 3amma, souvent 3la faille ma3roufa |
| Exploits | 33 393 | chi wahed sta3mel faille bach ydkhel |
| Fuzzers | 18 184 | kaysefto données ghariba bach y-plantiw program |
| DoS | 12 264 | kayghre9o service b requêtes bach y-bloquiwih |
| Reconnaissance | 10 491 | kayjassou 3la réseau 9bel l-attaque (scan dyal ports) |

Hetna 4 families 7it ma 3ndhomch lignes kafiya:

| Famille | Lignes | 3lach |
|---|---:|---|
| Analysis | 2 000 | chwiya |
| Backdoor | 1 746 | chwiya |
| Shellcode | 1 133 | chwiya |
| Worms | 130 | ghir 130 ligne, hadchi ma kaykafich |

Hadchi **limite** dyal l-projet, khaso ytbann f rapport: l-program ma kay3rafch had 4 smiyat. Ila jat wahed menhom, ghay7ottha f waheda men l-6.

## Étape 2 — fethna l-tableau w fretnah

L-fichier: `etape_02_auditer_dataset.py`

Téléchargina les fichiers officiels. F l-site, **les smiyat kanu maqloubin**: l-fichier l-sghir kan msemmi training, w l-kbir testing. T2ekkedna b l-3adad d-lignes (175 341 w 82 332) w rejj3na kol fichier l smitou s7i7a.

L-arqam dyal l-étape 1 t-confirmaw kamlin, wahed b wahed.

Kol ligne fih **45 colonnes**. Matalan l-ligne l-luwla dyal l-apprentissage: durée 0,12 seconde, protocole tcp, 6 paquets, famille Normal.

Chno lqina:

- **0 cases khawyin.**
- `label` dima mtafeq m3a smiya: 0 ila Normal, 1 ila attaque.
- Bzzaf d-lignes service dyalhom `-`. Had `-` ma3natha ma kan3arfouch l-service. Khllina l-ligne.
- Bzzaf d-**copies**. Neffs l-fiche mktouba bzzaf d-merrat, ghir `id` (raqem l-ligne) kaytbaddel. `id` machi ma3louma 3la réseau, 7ydnah.

Men ba3d ma hetna l-4 families nadrin, lqina:

- 66 939 copie zayda f les exercices
- 25 919 copie zayda f l-imtihan
- **4 216 so2al d l-imtihan kanu deja f les exercices**

Ila khllina les copies, l-model kaychouf neffs l-fiche bzzaf d-merrat w kayban 9wi aktar men l-haqiqa. Khllina **ghir copie waheda**, w hetna men l-imtihan les so2alat li deja tchafou.

Generic kan bayen 40 000 ligne, walakin bzzaf menhom copies. Men ba3d t-nettiya bqaw **4 181 fiches mkhtalfin**. 4 181 mazal kafi. Worms b 130, la.

Les fichiers li ghadi nsta3mlu men ba3d:

| Fichier | Lignes |
|---|---:|
| `data/entrainement_6_classes.csv` | 103 393 |
| `data/examen_6_classes.csv` | 53 813 |

L-families f fichier d'apprentissage men ba3d t-nettiya:

| Famille | Lignes mkhtalfin |
|---|---:|
| Normal | 51 890 |
| Exploits | 19 844 |
| Fuzzers | 16 150 |
| Reconnaissance | 7 522 |
| Generic | 4 181 |
| DoS | 3 806 |

Les fichiers officiels l-asliyin baqyin f `data/`. Ma msehnahomch.

## Étape 3 — awal model: régression logistique

L-fichier: `etape_03_baseline.py`

Had l-model howa l-baseline, ya3ni l-model l-basit bach nqarnu m3ah les modèles li men ba3d.

Chno ddar:

1. Qra les exercices w l-imtihan.
2. Khbba `attack_cat` (l-jawab) w `label` (ila 3tinah lih ghayghelesh).
3. Hwwel l-klam (`tcp`, `http`, ...) l arqam.
4. L-arqam l-kbar (octets) w l-arqam s-sghar (durée 0,12s) darhom f **neffs l-échelle**, bach arqam kbir ma yghattich 3la sghir.
5. T3ellem **ghir** men les exercices. L-imtihan ma chafhach.
6. 3la kol famille kay3ti **note**. L-famille li 3ndha akbar note hiya l-jawab.
7. Normal 3ndo 51 890 ligne w DoS ghir 3 806. Golina lih y3ti **neffs l-ahammiya l kol famille**.

T3ellem f **5,4 secondes**. Jawb 3la 53 813 ligne dyal l-imtihan f **0,11 seconde**.

### Menin ja 62,3

Kol ligne, l-model kay3ti smiya. Kan7esbo chhal d-merrat smiya li galha hiya l-smiya l-haqiqia.

- lignes s7ah: **33 550**
- lignes d l-imtihan: **53 813**

33 550 / 53 813 = 0,623, ya3ni **62,3 3la 100**.

Matalan l-3 lignes l-luwlin d l-imtihan ghaltin: l-haqiqa Normal, w howa gal Fuzzers. Hadi **fausse alerte**.

### Menin ja macro-F1 = 0,55

62,3 kay7seb kol ligne b neffs l-wazn. Normal wahedha fiha 33 832 ligne men 53 813, idan ila jawb mzyan 3la Normal, l-pourcentage kaytle3 bzzaf.

macro-F1 3endha tariqa khra. L-famille, kber wla sghar, 3ndha **note waheda**, w men ba3d kandiru l-moyenne dyal 6 notes.

L kol famille, jouj so2alat:

- **Rappel:** men les lignes li homa b s-s7a7 had l-famille, chhal rje3hom.
- **Précision:** men les merrat li gal had s-smiya, chhal fihom kan 3endo l-haqq.

Note dyal famille waheda (F1):

F1 = 2 × précision × rappel / (précision + rappel)

Matal b **Fuzzers**:

- rje3 3 805 Fuzzers vrais men 4 810, idan rappel = 0,791
- gal "Fuzzers" 14 403 merra, w ghir 3 805 kanu s7ah, idan précision = 0,264
- F1 dyal Fuzzers = 0,396

Kayrje3 bzzaf d Fuzzers, walakin kaygoul had s-smiya bzzaf, 7ta 3la lignes Normal. 3la had l-sabab note dyalo ghir 0,40.

| Famille | Lignes vrais | Rje3hom mzyan | Chhal merra gal had s-smiya | F1 |
|---|---:|---:|---:|---:|
| Normal | 33 832 | 19 955 | 20 235 | 0,738 |
| Generic | 3 418 | 2 770 | 3 068 | 0,854 |
| Exploits | 7 590 | 4 553 | 7 238 | 0,614 |
| Fuzzers | 4 810 | 3 805 | 14 403 | 0,396 |
| DoS | 1 694 | 451 | 1 972 | 0,246 |
| Reconnaissance | 2 469 | 2 016 | 6 897 | 0,430 |

macro-F1 = (0,738 + 0,854 + 0,614 + 0,396 + 0,246 + 0,430) / 6 = **0,55**

DoS hiya l-famille s3iba. Melli l-ligne b s-s7a7 DoS, l-model kajawab **Exploits** (634 merra) kter men **DoS** (451 merra). L-arqam dyal had jouj attaques kaytshabho.

Fausses alertes: 3la 100 ligne b s-s7a7 Normal, **41** kaygoul 3lihom attaque.
Attaques li fathoum: 3la 100 attaque vrais, ghir **1,4** kaygoul 3lihom Normal.

Ya3ni kayghewwet bzzaf, walakin kayflet qlil d-attaques.

## Étape 4 — forêt d'arbres w détection d'anomalies

L-fichier: `etape_04_modeles_ml.py`

Zedna jouj modèles, w qarnahom m3a l-étape 3, **3la neffs l-imtihan**.

### 1) Forêt d'arbres (Random Forest)

L-sujet kaygoul XGBoost **wla** forêt d'arbres. Khdina l-forêt 7it l-vote sahla, w l-outil deja installé (XGBoost ma kaynach f had l-machine).

80 chajra. Kol chajra katsowwel so2alat ("durée twila?", "protocole tcp?") w men ba3d katqterah smiya. Smiya li 3ndha kter votes hiya l-jawab. Kol chajra katwaqef men ba3d 20 so2al, bach ma t7fedch les exercices b l-qalb.

Résultat:

| | Bon smiya | macro-F1 |
|---|---:|---:|
| Régression logistique | 62,3 3la 100 | 0,55 |
| Forêt d'arbres | **70,3 3la 100** | **0,68** |

70,3 t-7esbet bhal 62,3: smiyat s7ah, mqsoumin 3la 53 813.
macro-F1 t-7eseb bhal l-étape 3: note l kol famille, men ba3d l-moyenne. Tle3at men 0,55 l **0,68**.

DoS t7essnet: men 26,6 3la 100, l **50,4 3la 100**. 3la 1 694 DoS vrais, l-forêt galet DoS 854 merra, w Exploits 642 merra. Mazal katkhelt DoS m3a Exploits, walakin daba DoS hiya l-jawab li katgoulou kter.

Fausses alertes nezlu men 41 3la 100 l **35,2 3la 100**.
Attaques li fathoum: **1,1 3la 100**.

### 2) Forêt d'isolation (Isolation Forest)

Hadi ma kat3allemch smiyat d-attaques. Kat3allem **ghir les lignes Normal**. Ligne li b3ida bzzaf 3la Normal, katgoul 3liha "attaque", bla smiya.

Hetna l-barre 3alia: taqriban **1 ligne normal 3la 100** ymken tkoun chwiya ghariba. Ghir li aghrab men hadchi kayt-3tabar alerte.

Résultat 3la "Normal wla attaque" (bla smiya):

| Model | Jawab s7i7 | Fausses alertes | Attaques li fathoum |
|---|---:|---:|---:|
| Régression logistique | 73,7 3la 100 | 41,0 3la 100 | 1,4 3la 100 |
| Forêt d'arbres | 77,5 3la 100 | 35,2 3la 100 | 1,1 3la 100 |
| Forêt d'isolation | 64,8 3la 100 | **1,1 3la 100** | **93,0 3la 100** |

L-forêt d'isolation makatghewwetch bzzaf: 1,1 fausse alerte 3la 100. Walakin katflet **93 attaque 3la 100**.

L-sabab: f had l-tableau, arqam d-attaques qrib bzzaf l arqam dyal trafic normal. Melli l-barre 3alia, presque ga3 l-attaques kaybano bhal normal. Ma kaynach macro-F1 l had l-model, 7it ma kaykhtarach bin DoS, Exploits, Fuzzers, etc.

**Daba, l-forêt d'arbres hiya l-a7san men t-tlata:** kter dyal smiyat s7ah, aqal fausses alertes men régression, w qlil d-attaques li katflet.

## Chno baqi

Feuille de route dyal l-projet fih 9 semaines. Derna 4:

| Étape | Chno | Statut |
|---|---|---|
| 1 | Khtiyar dyal families | kamla |
| 2 | Audit w t-nettiya dyal données | kamla |
| 3 | Baseline: régression logistique | kamla |
| 4 | Forêt d'arbres + forêt d'isolation | kamla |
| 5 | Model deep learning sghir (MLP wla CNN-1D) | mazal |
| 6 | Explications (SHAP) w calibration | mazal |
| 7 | API (FastAPI) + dashboard (Streamlit) | mazal |
| 8 | Tests, FPR, temps de réponse | mazal |
| 9 | Démonstration comparative | mazal |

## Fin les fichiers

```
etape_01_choisir_classes.py    chmen families khlina, w 3lach
etape_02_auditer_dataset.py    kayfteh l-tableau, kay7seb, w kaykhrej fichiers nqiyin
etape_03_baseline.py           régression logistique
etape_04_modeles_ml.py         forêt d'arbres, forêt d'isolation, w l-comparaison
data/                          les tableaux
```
