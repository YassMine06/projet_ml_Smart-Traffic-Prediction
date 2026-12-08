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

# Guide de présentation vidéo — 10 minutes (Smart Traffic Prediction)

> **Répartition équitable : 4 membres × 2 min 30 = 10 minutes.**
>
> | Partie | Plage horaire | Intervenant | Filière | Diapositives |
> |---|---|---|---|---|
> | 1 | 00:00 – 02:30 | **MAJOCH Yassmine** (responsable) | GLSID | 1 – 2 |
> | 2 | 02:30 – 05:00 | **KANBOUCH Ikram** | GLSID | 3 – 4 |
> | 3 | 05:00 – 07:30 | **MONYBE Lina** | CCN | 5 – 6 (+ vidéo Manim) |
> | 4 | 07:30 – 10:00 | **CHATAR Imane** | CCN | 7 – 10 |
>
> Diaporama : `slides.html` (chronomètre intégré en haut). **F** = plein écran, **← →** = navigation, **Espace** = suivant.

---

## Texte oral suggéré pour chaque intervenant

> **Important :** Ces textes sont des *repères*, pas des scripts à lire mot à mot. Adaptez-les à votre style. L'objectif est d'être naturel, clair et de montrer que vous maîtrisez le sujet.

---

## PARTIE 1 — 00:00 → 02:30 | MAJOCH Yassmine (GLSID) — Diapos 1 et 2

### Diapo 1 — Page de titre (≈ 0:00 – 0:35)

**Texte suggéré :**
> « Bonjour à tous. Je m'appelle Yassmine MAJOCH, je suis en GLSID et je suis la responsable de notre groupe. Avec Ikram, Lina et Imane, nous vous présentons notre projet de Machine Learning de Semestre 3 : **Smart Traffic Prediction**.
>
> L'objectif : prédire le volume horaire de véhicules sur une autoroute réelle — l'Interstate 94 à Minneapolis — à partir de l'heure, du jour de la semaine, du mois et des conditions météorologiques. C'est un problème concret de "ville intelligente" : anticiper les pics de trafic permet d'optimiser la signalisation, d'informer les usagers et de réduire les émissions liées aux embouteillages.
>
> Notre modèle est une régression linéaire multiple, développée **entièrement from scratch** en Python/NumPy, sans utiliser les classes d'apprentissage de Scikit-Learn. Nous travaillons sur un jeu de données réel de l'UCI : 48 204 observations. »

### Diapo 2 — Le problème (≈ 0:35 – 2:30)

**Texte suggéré :**
> « Pourquoi ce projet ? Dans les grandes villes, la congestion coûte du temps, de l'argent et pollue. Si on peut prédire le trafic une heure à l'avance, on peut adapter les feux, suggérer des itinéraires alternatifs, réduire les émissions.
>
> Notre tâche est un problème de **régression** : la cible est continue (0 à 7 280 véhicules/heure). On ne fait pas de la classification — on veut un chiffre précis.
>
> Les données viennent de l'UCI Machine Learning Repository : "Metro Interstate Traffic Volume", collectées toutes les heures sur l'I-94 à Minneapolis d'octobre 2012 à septembre 2018. 48 204 lignes, 11 variables brutes. La cible `TrafficVolume` : nombre de véhicules par heure.
>
> On a nettoyé les données : conversion Kelvin → Celsius, correction des températures aberrantes (zéros capteurs), écrêtage des précipitations extrêmes. Aucune valeur manquante ne reste.
>
> Je passe la parole à Ikram pour l'analyse exploratoire et l'ingénierie des variables. »

---

## PARTIE 2 — 02:30 → 05:00 | KANBOUCH Ikram (GLSID) — Diapos 3 et 4

### Diapo 3 — Les données / Exploration (≈ 2:30 – 3:45)

**Texte suggéré :**
> « Bonjour, je m'appelle Ikram KANBOUCH, je suis en GLSID. Regardons ce que les données nous racontent.
>
> L'exploration révèle **deux pics nets** chaque jour ouvré : le matin entre 7h et 9h (pic vers 8h, ~4 700 véhicules/h) et le soir entre 16h et 19h (pic vers 16h-17h, ~5 600 véhicules/h). La nuit, le trafic chute sous 1 000 véhicules/h.
>
> Le week-end, le profil change complètement : pas de pic matinal, une montée progressive jusqu'à un plateau l'après-midi (~4 200 véhicules/h), puis redescente. Le dimanche est le jour le plus calme (~2 400 véhicules/h en moyenne), le vendredi le plus chargé (~3 700).
>
> Côté météo : la neige, la pluie forte et le brouillard réduisent significativement le volume. Les jours fériés ressemblent aux dimanches.
>
> Ces motifs **non-linéaires** et **différents selon le type de jour** expliquent pourquoi une régression linéaire simple sur l'heure ne suffit pas — il faut encoder l'interaction heure × week-end. »

### Diapo 4 — Ingénierie des variables (≈ 3:45 – 5:00)

**Texte suggéré :**
> « Pour rendre le problème linéairement modélisable, nous avons créé des variables dérivées :
>
> - **Indicateurs de pointe** : `MorningRush` (7-9h), `EveningRush` (16-19h)
> - **Type de jour** : `IsWeekend`, `IsMonday`, `IsFriday`, `IsSunday`
> - **Météo** : `IsRaining`, `IsSnowing`, `TempHot` (>30°C), `TempCold` (<0°C)
> - **Le point clé** : 24 variables d'interaction `HourWeekend_XX` = 1 si (heure = XX) ET (week-end), 0 sinon. Cela permet d'apprendre **deux courbes horaires distinctes** : une pour les jours ouvrés, une pour le week-end.
>
> Encodage : one-hot sur Heure, Jour, Mois, Météo (première modalité = référence pour éviter la collinéarité). Puis standardisation Z-score (centrage-réduction) avec notre propre `StandardScalerFromScratch` — fit sur le train uniquement, pas de data leakage.
>
> Total : **88 variables explicatives** (14 numériques + 24 interactions + 50 dummies). Sans les interactions, R² = 83,76 % ; avec, R² = 93,49 %. Le gain de ~9,7 points vient entièrement de la capture des profils horaires différenciés week-end/semaine. `Month` n'est pas repris en numérique (déjà en one-hot) et `Snow_mm` est exclu (99,87 % de zéros).
>
> Je passe la parole à Lina pour les mathématiques du modèle. »

---

## PARTIE 3 — 05:00 → 07:30 | MONYBE Lina (CCN) — Diapos 5, 6 + Vidéo Manim

### Diapo 5 — Transformer l'heure en informations exploitables (≈ 5:00 – 5:45)

**Texte suggéré :**
> « Bonjour, je m'appelle Lina MONYBE, je suis en CCN. Cette diapo résume la pipeline de prétraitement en 4 étapes :
>
> 1. **Variables brutes** : calendrier + météo + climat
> 2. **Variables dérivées** : pointes, week-end, conditions extrêmes
> 3. **Interactions heure × week-end** : l'innovation clé — 24 variables binaires
> 4. **Encodage + standardisation** : découpage des indices **d'abord**, puis one-hot (drop first) et Z-score from scratch ajustés sur le train uniquement
>
> Le message important : une variable "heure" linéaire ne peut pas représenter deux pics. L'interaction `HourWeekend_h` sépare explicitement les deux régimes. »

### Diapo 6 — Le modèle mathématique (≈ 5:45 – 6:10)

**Texte suggéré :**
> « Notre modèle est la régression linéaire multiple classique :
>
> **Prédiction** : $\hat{y} = X \cdot W + b$
>
> **Coût (MSE/2)** : $J(W,b) = \frac{1}{2m} \sum (\hat{y}_i - y_i)^2$ — le facteur 1/2 simplifie la dérivée.
>
> **Gradients** (calcul matriciel) :
> - $\nabla_W J = \frac{1}{m} X^T (\hat{y} - y)$
> - $\nabla_b J = \frac{1}{m} \sum (\hat{y}_i - y_i)$
>
> **Mise à jour** (descente de gradient batch) :
> - $W \leftarrow W - \alpha \nabla_W J$
> - $b \leftarrow b - \alpha \nabla_b J$
>
> Tout est implémenté en NumPy pur. Pas de `sklearn.linear_model` dans le cœur de l'algorithme. On a aussi implémenté la régularisation Ridge (terme $\lambda \|W\|^2$ dans le coût) et la solution analytique (équations normales) pour validation. »

### Vidéo Manim (≈ 6:10 – 6:55) — **Lancer la vidéo ici**

> « La vidéo Manim (≈ 1 minute) illustre : les données réelles avec leurs deux pics, l'échec d'une droite unique, l'apport des interactions heure×week-end, la parabole du coût MSE, la descente de gradient, et la dérivation des formules de gradient. »

### Diapo 7 — Entraînement (≈ 6:55 – 7:30)

**Texte suggéré :**
> « Configuration : taux d'apprentissage α = 0,05, 1 500 itérations, 38 564 exemples d'entraînement, 9 640 de test.
>
> Le coût initial est de 7,27 millions, il descend rapidement puis se stabilise vers 132 954 — convergence nette, pas d'oscillation.
>
> Validation croisée 5-fold : R² moyen = 93,28 % ± 0,35 % (RMSE moyenne 514,7, MAE moyenne 325,3). Chaque pli réajuste son propre encodeur et son propre scaler sur son propre jeu d'entraînement. La performance est stable, pas un artefact d'un découpage chanceux.
>
> Régularisation Ridge testée (λ = 0, 0,1, 1, 10, 50) : aucun gain (93,4932 % à λ = 0, 93,4682 % à λ = 50), le modèle n'est pas en surapprentissage (88 variables pour ~38k exemples, ratio confortable). On garde λ = 0.
>
> Je passe la parole à Imane pour les résultats finaux. »

---

## PARTIE 4 — 07:30 → 10:00 | CHATAR Imane (CCN) — Diapos 8, 9, 10

### Diapo 8 — Résultats (≈ 7:30 – 8:30)

**Texte suggéré :**
> « Bonjour, je m'appelle Imane CHATAR, je suis en CCN. Sur les 9 640 observations de test (jamais vues à l'entraînement) :
>
> - **R² = 93,49 %** — le modèle explique 93,5 % de la variance du trafic
> - **RMSE = 507 véhicules/heure** — erreur quadratique moyenne
> - **MAE = 322 véhicules/heure** — erreur absolue moyenne
> - **R² ajusté = 93,43 %** (pénalise le nombre de variables)
>
> Comparaison avec `sklearn.linear_model.LinearRegression` sur les mêmes données standardisées :
> - MSE : 257 236 vs 256 102
> - RMSE : 507,18 vs 506,06
> - MAE : 322,03 vs 319,17
> - R² : 93,49 % vs 93,52 %
>
> Écart relatif ≤ 0,9 % sur chaque métrique (0,44 % MSE, 0,22 % RMSE, 0,90 % MAE, 0,03 % R²) — implémentation from scratch **validée mathématiquement**.
>
> L'apport des interactions : sans elles, R² = 83,76 %, RMSE = 801,38, MAE = 581,85 ; avec, R² = 93,49 %, RMSE = 507,18, MAE = 322,03. L'erreur moyenne est divisée par ~1,8 (ablation réelle calculée sur le même jeu de test). »

### Diapo 9 — Livrables : Application & Manim (≈ 8:30 – 9:20)

**Texte suggéré :**
> « Deux livrables interactifs complètent le notebook :
>
> 1. **Application Streamlit** (`streamlit run app.py`) : l'utilisateur saisit heure, jour, mois, météo, température, précipitations, nébulosité, jour férié → le modèle prédit le volume, affiche la catégorie de circulation (fluide/modéré/dense/bouchon) et un graphique des 15 variables les plus contributives. Onglets : EDA, convergence, validation croisée, comparaison Ridge.
>
> 2. **Vidéo Manim** (intégrée dans la diapo) : animation pédagogique des formules — données réelles, interactions, coût MSE, gradients, descente de gradient, résultats. »

### Diapo 10 — Conclusion (≈ 9:20 – 10:00)

**Texte suggéré :**
> « Pour conclure :
>
> - Modèle de régression linéaire multiple **100 % from scratch** (coût, gradients, descente de gradient, one-hot, standardisation, métriques, validation croisée, régularisation)
> - Données réelles UCI : 48 204 observations, I-94 Minneapolis, 2012-2018
> - Innovation : 24 interactions `HourWeekend_XX` → R² 83,76 % → 93,49 %
> - Résultats validés : écart ≤ 0,9 % avec Scikit-Learn, sans aucune fuite de données
> - Stabilité confirmée : 5-fold CV = 93,28 % ± 0,35 %
> - Application Streamlit + vidéo Manim pour la démonstration
>
> Merci pour votre attention. Nous sommes à votre disposition pour vos questions. »

---

## Astuces pour le jour J

1. **Chronométrez-vous** à l'avance : chaque partie doit tenir en 2'30" ± 10".
2. **Ne lisez pas** les diapos — elles sont un support visuel. Parlez au jury.
3. **Transitions** : "Je passe la parole à..." + nom + prénom + filière.
4. **Vidéo Manim** : lancez-la au bon moment (diapo 6→7), laissez-la tourner (≈ 1 min), commentez si besoin.
5. **Streamlit** : si le temps le permet, démo 30 sec en direct sur diapo 9.
6. **Questions** : voyez la section "Préparation aux questions du professeur" ci-dessous.

---

## PRÉPARATION AUX QUESTIONS DU PROFESSEUR

### Questions techniques probables et réponses suggérées

| # | Question | Réponse courte (à développer) |
|---|---|---|
| 1 | **Pourquoi la régression linéaire ?** | Problème de régression (cible continue), interprétable, baseline solide, TDs l'ont couverte en profondeur. Non-linéarité gérée par feature engineering (interactions), pas par changement de modèle. |
| 2 | **Pourquoi from scratch ?** | Exigence du projet. Montre la compréhension : coût MSE, gradients, descente de gradient, regularization, métriques. Validation par comparaison avec Scikit-Learn (écart ≤ 0,9 % sur chaque métrique). |
| 3 | **Comment avez-vous géré la non-linéarité ?** | Pas par polynômes (curse of dimensionality) mais par **interactions heure × week-end** (24 variables binaires). Capture deux régimes horaires distincts. Gain R² +9,7 pts. |
| 4 | **Pourquoi one-hot avec drop first ?** | Évite la collinéarité parfaite (somme des dummies = 1). La modalité de référence est absorbée dans le biais $b$. |
| 5 | **Comment évitez-vous le data leakage ?** | Le **découpage des indices précède tout ajustement** : encodeur et scaler sont fit sur le train uniquement, puis `transform` appliqué au test et aux nouvelles prédictions. En validation croisée, **chaque pli réajuste son propre préprocesseur** sur son propre train. |
| 6 | **Pourquoi α = 0,05 et 1500 itérations ?** | α trop petit → convergence lente ; α trop grand → divergence. 0,05 donne une descente monotone stable. 1500 itérations : coût stabilisé (plateau). |
| 7 | **Pourquoi pas de régularisation (λ = 0) ?** | Ratio exemples/variables = 38 564 / 88 ≈ 438. Pas de surapprentissage (R² train ≈ R² test). Ridge testé : aucun gain (93,4932 % à λ = 0, 93,4682 % à λ = 50). |
| 8 | **Comment validez-vous la convergence ?** | Courbe du coût : décroît monotone (7 274 596 → 132 954), se stabilise. Pas d'oscillation. Validation croisée 5-fold : R² stable (93,28 % ± 0,35 %). |
| 9 | **Pourquoi RMSE et MAE différentes de sklearn ?** | Scikit-Learn résout les équations normales (solution exacte des moindres carrés), nous arrêtons la descente de gradient à 1 500 itérations : écart ≤ 0,9 % sur chaque métrique. Ordre de grandeur identique. |
| 10 | **Quelles sont les limites du modèle ?** | - Linéaire dans les features (mais interactions gèrent le non-linéaire principal)<br>- Extrapolation risquée hors plage d'entraînement<br>- Ne capture pas effets temporels longs (ex: croissance annuelle)<br>- Météo simplifiée (11 catégories, pas de prévision) |
| 11 | **Pourquoi ce dataset ?** | Données réelles UCI, volume horaire continu, variables météo/calendrier riches, 48k exemples = taille confortable pour from scratch. Problème concret (ville intelligente). |
| 12 | **Comment interprétez-vous les poids ?** | Variables standardisées → poids = effet d'1 écart-type. Top positifs : `Hour_6` (+936), `Hour_15` (+920), `MorningRush` (+817), `EveningRush` (+804). Top négatifs : `HourWeekend_7` (−404), `IsWeekend` (−127). Météo : `Clouds_pct` (−50), `Rain_mm` (−26), `Weather_Snow` (−25). Cohérent avec l'EDA. |
| 13 | **Pourquoi pas de polynômes sur l'heure ?** | 24 heures → degré 2 = 276 features, degré 3 = 2600+ features. Risque de surapprentissage, instabilité numérique. Interactions ciblées (24) plus parcimonieuses. |
| 14 | **Comment gérez-vous les catégories météo rares ?** | One-hot garde toutes les modalités observées. Fréquences suffisantes dans 48k exemples. Pas de regroupement manuel nécessaire. |
| 15 | **Qu'auriez-vous fait avec plus de temps ?** | - Essayer régularisation Lasso (sélection de variables)<br>- Features temporelles : lag 1h, moyenne glissante 3h<br>- Modèle non-linéaire (Random Forest, XGBoost) en benchmark<br>- Déploiement API + monitoring drift |

---

## Questions "pièges" et comment les gérer

| Question piège | Réponse honnête |
|---|---|
| "Votre R² est trop beau, il y a du leakage ?" | "Non. Le découpage des indices précède l'ajustement : encodeur et scaler sont fit sur le train uniquement, puis transform appliqué au test. En CV, chaque pli réajuste son propre préprocesseur sur son propre train. Split aléatoire reproductible (seed=42). CV 5-fold confirme la stabilité (93,28 % ± 0,35 %)." |
| "Pourquoi pas de validation temporelle (time series split) ?" | "Bon point. Le split aléatoire mélange les années. En production, on utiliserait un split chronologique (entraînement sur 2012-2017, test sur 2018). Ici, l'objectif pédagogique était la régression from scratch." |
| "Votre modèle prédit des volumes négatifs ?" | "Oui, théoriquement. On borne la prédiction à [0, 7280] dans l'application. Le coût MSE ne pénalise pas la négativité, mais les données d'entraînement sont toutes positives." |
| "La météo est-elle causale ou juste corrélée ?" | "Corrélée. La météo influence le trafic (moins de sorties sous la neige) mais le trafic n'influence pas la météo. Attention : en production, il faut une *prévision* météo fiable." |

---

## Checklist finale avant la soutenance

- [ ] Notebook exécuté sans erreur (`modele_regression_lineaire_from_scratch.ipynb`)
- [ ] Vidéo Manim générée et lisible (`manim/VideoMathematiqueComplete.mp4`)
- [ ] Application Streamlit lancée et testée (`streamlit run app.py`)
- [ ] Présentation HTML ouverte en plein écran (F), navigation testée
- [ ] Chaque membre connaît son texte (± 10 % du temps imparti)
- [ ] Transitions répétées : "Je passe la parole à..."
- [ ] Temps total ≈ 10 min (chronométré)
- [ ] Copies de sauvegarde : notebook, dataset, vidéo, présentation
- [ ] Questions professeurs révisées par chaque membre

---

*Bon courage pour la soutenance ! L'équipe a fait un travail solide — montrez-le avec confiance.*