# Projet Machine Learning S3 : Smart Traffic Prediction — Régression Linéaire "From Scratch" sur données réelles

Ce projet a été réalisé dans le cadre du module **Machine Learning (Semestre 3 - Cycle d'Ingénieur)**.  
Il répond à l'ensemble des consignes du sujet :

1. **Modèle développé "from scratch" :** régression linéaire multiple en Python/NumPy (coût MSE, dérivation analytique des gradients, descente de gradient vectorisée, StandardScaler, encodeur one-hot multi-colonnes et métriques).
2. **Jeu de données RÉEL :** *Metro Interstate Traffic Volume* (UCI Machine Learning Repository) — **48 204 observations horaires** collectées sur l'I-94 à Minneapolis d'octobre 2012 à septembre 2018.
3. **Illustrations mathématiques Manim :** vidéo `manim/VideoMathematiqueComplete.mp4` — observations réelles de trafic, échec d'une droite unique, apport des interactions heure × week-end, coût MSE, dérivation des gradients par la règle de la chaîne et résultats obtenus.
4. **Application de prédiction :** interface Streamlit pour estimer le volume de trafic selon l'heure, le jour, la météo, la température et les précipitations.
5. **Notebook du modèle :** `modele_regression_lineaire_from_scratch.ipynb` entièrement exécuté avec commentaires nominatifs.
6. **Support de présentation (10 min) :** guide minute par minute, slides HTML avec chronomètre et PowerPoint.

---

## Membres du groupe

<!--
=============================================================================
PROJET MACHINE LEARNING S3 — SMART TRAFFIC PREDICTION
Responsable de groupe (remise des livrables) : MAJOCH Yassmine | GLSID
Membres du groupe et filières :
  - MAJOCH Yassmine  | GLSID
  - KANBOUCH Ikram   | GLSID
  - MONYBE Lina      | CCN
  - CHATAR Imane     | CCN
Encadrant : Professeur du Module Machine Learning S3
=============================================================================
-->

* **MAJOCH Yassmine** *(GLSID)* — **responsable du groupe**, remise des livrables
* **KANBOUCH Ikram** *(GLSID)*
* **MONYBE Lina** *(CCN)*
* **CHATAR Imane** *(CCN)*

---

## 🎯 Problématique

Prédire le **volume horaire de véhicules** (0 à 7 280 véhicules/heure) sur un axe autoroutier réel à partir de :

* l'**heure** et du **jour de la semaine**, du **mois**,
* des **conditions météorologiques** (Clear, Clouds, Rain, Snow, Mist, Fog, Thunderstorm, …),
* de la **température**, de la **pluie**, de la **neige** et de la **nébulosité**,
* du **caractère férié** du jour.

**Intérêt :** villes intelligentes, transport et environnement — anticiper les pics permet d'optimiser la signalisation, d'informer les voyageurs et de réduire les émissions liées aux bouchons.

---

## 📚 Source des données (citation)

> Hogue, A. (2018). *Metro Interstate Traffic Volume* [Dataset]. **UCI Machine Learning Repository**.  
> https://doi.org/10.24432/C5X20J — https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume

Le script `prepare_dataset.py` télécharge l'archive officielle, nettoie les données (températures aberrantes, pluies extrêmes) et produit `dataset/traffic.csv`.

---

## Organisation des dossiers

```text
PROJET/
├── app.py                                             # Application Streamlit
├── prepare_dataset.py                                 # Téléchargement + nettoyage du jeu réel UCI
├── generate_notebook.py                               # Générateur/exécuteur du notebook
├── modele_regression_lineaire_from_scratch.ipynb     # Notebook exécuté (racine)
├── README.md
│
├── dataset/
│   ├── traffic.csv                                    # 48 204 observations réelles (nettoyées)
│   ├── Metro_Interstate_Traffic_Volume.csv.gz         # Archive brute UCI (provenance)
│   └── README.md                                      # Description des variables et citation
│
├── src/
│   ├── __init__.py
│   └── linear_regression.py                           # Modèle from scratch + scaler + one-hot + métriques
│
├── notebook/
│   ├── modele_regression_lineaire_from_scratch.ipynb
│   └── traffic.csv
│
├── manim/
│   ├── scenes_math_regression_lineaire.py
│   └── VideoMathematiqueComplete.mp4
│
└── presentation/
    ├── GUIDE_PRESENTATION_VIDEO_10MIN.md
    ├── slides.html
    ├── Soutenance_Projet_ML_10min.pptx
    └── generate_pptx.py
```

---

## Exécution rapide

```powershell
cd PROJET
python prepare_dataset.py          # (re)télécharge et nettoie les données UCI
python generate_notebook.py        # régénère le notebook exécuté
streamlit run app.py               # application sur http://localhost:8501
```

Le diaporama `presentation/slides.html` s'ouvre dans le navigateur (**N** = notes, **F** = plein écran).

---

## Résultats sur l'ensemble de test (9 640 observations, jamais vues à l'entraînement)

| Métrique | Notre modèle From Scratch | Scikit-Learn |
|---|:---:|:---:|
| **MSE** | 257 239,1 | 257 239,1 |
| **RMSE** | 507,19 véhicules/h | 507,19 |
| **MAE** | 322,09 véhicules/h | 322,09 |
| **R²** | **93,49 %** | 93,49 % |
| **R² ajusté** | 93,43 % | — |
| **Coût initial → final** | 7 274 598 → 132 880 | Convergence régulière |

> Résultats strictement identiques à Scikit-Learn, ce qui valide l'implémentation.

### 🚀 Améliorations apportées

1. **Interactions heure × week-end :** 24 variables `HourWeekend_XX` captent des profils horaires très différents les jours ouvrés et le week-end. Le R² passe de **83,65 % à 93,49 %** et la RMSE de **804 à 507 véhicules/heure**.
2. **Mois en one-hot :** la saisonnalité n'est plus contrainte d'être linéaire.
3. **Régularisation Ridge from scratch :** $\lambda \in \{0, 0{,}1, 1, 10, 50\}$ testé ; aucun gain (pas de surapprentissage), $\lambda = 0$ retenu.
4. **Validation croisée 5-fold from scratch :** **R² moyen 93,29 % ± 0,39 %**, RMSE moyenne 514,6 véhicules/heure — la performance est stable, pas un artefact d'un découpage unique.
5. **90 variables explicatives** (au lieu de 55), application Streamlit enrichie d'une section dédiée à la validation croisée et à la comparaison des $\lambda$.

> Sur un volume moyen de 3 260 véhicules/heure, l'erreur moyenne tombe à 322 véhicules/h contre 584 avant amélioration.

---

## ✅ Conformité

| Consigne | Livrable |
|---|---|
| Modèle from scratch | `src/linear_regression.py` (aucun `sklearn.linear_model` dans le cœur) |
| Jeu de données réel | UCI Metro Interstate Traffic Volume — 48 204 lignes |
| Illustrations mathématiques | Script Manim + vidéo MP4 |
| Application de prédiction | `app.py` (Streamlit) |
| Notebook exécuté | `modele_regression_lineaire_from_scratch.ipynb` |
| Présentation 10 min | `presentation/` (guide, HTML, PPTX) |
