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
> | 4 | 07:30 – 10:00 | **CHATAR Imane** | CCN | 7 – 9 |
>
> Diaporama : `slides.html` (chronomètre intégré). **N** = notes orateur, **F** = plein écran, ← → = navigation.

---

## Partie 1 — 00:00 → 02:30 | MAJOCH Yassmine (GLSID) — Diapos 1 et 2

### 00:00 – 00:35 | Introduction (Diapo 1)
> « Bonjour, je m'appelle Yassmine MAJOCH, je suis en GLSID et je suis la responsable du groupe. Nous vous présentons notre projet de Machine Learning de Semestre 3 : **Smart Traffic Prediction**. À partir de l'heure, du jour et de la météo, nous prédisons le volume de véhicules sur une autoroute réelle. C'est un enjeu de ville intelligente : anticiper les pics permet de réduire les temps de trajet et les émissions de CO₂. Nous avons choisi la régression linéaire multiple, implémentée entièrement from scratch. »

### 00:35 – 02:30 | Le jeu de données réel (Diapo 2)
> « Notre jeu de données est *Metro Interstate Traffic Volume*, publié par l'UCI Machine Learning Repository. Il a été collecté chaque heure sur l'Interstate 94 à Minneapolis d'octobre 2012 à septembre 2018 : **48 204 observations**. Pour chaque heure, nous avons la météo, la température, la pluie, la neige, la nébulosité et un indicateur de jour férié. La cible est le nombre de véhicules par heure, entre 0 et 7 280. Nous avons nettoyé les températures aberrantes et écrêté les pluies extrêmes. Travailler sur des données réelles rend le problème plus difficile mais bien plus crédible. Je passe la parole à Ikram. »

---

## Partie 2 — 02:30 → 05:00 | KANBOUCH Ikram (GLSID) — Diapos 3 et 4

### 02:30 – 03:45 | Analyse exploratoire (Diapo 3)
> « Bonjour, je m'appelle Ikram KANBOUCH, je suis en GLSID. L'analyse exploratoire révèle deux pics nets : le matin entre 7h et 9h, et le soir entre 16h et 19h, principalement en semaine. Le trafic chute la nuit, le week-end et les jours fériés. La neige, la pluie et le brouillard réduisent également le volume. Ces motifs réels motivent notre ingénierie des variables. »

### 03:45 – 05:00 | Ingénierie des variables (Diapo 4)
> « Une régression brute sur l'heure seule ne peut pas capturer deux pics. Nous avons donc encodé l'heure, le jour, la météo et le mois en one-hot, ajouté les indicateurs de pointe, de week-end, de précipitations et de températures extrêmes, puis standardisé toutes les variables avec notre propre StandardScaler. Nous obtenons **90 variables explicatives**, dont 24 interactions *heure × week-end* : c'est l'amélioration décisive qui fait passer le R² de 83,65 % à plus de 93 %. Le problème devient linéairement modélisable. Je passe la parole à Lina. »

---

## Partie 3 — 05:00 → 07:30 | MONYBE Lina (CCN) — Diapos 5 et 6 (+ vidéo Manim)

### 05:00 – 06:10 | Mathématiques (Diapo 5)
> « Bonjour, je m'appelle Lina MONYBE, je suis en CCN. Le modèle est ŷ = XW + b. Nous minimisons la MSE divisée par deux : J = 1/(2m) Σ(ŷᵢ − yᵢ)², le facteur 1/2 simplifiant la dérivation. Par la règle de la chaîne, nous obtenons les gradients vectorisés : ∇W J = 1/m Xᵀ(ŷ−y) et ∇b J = 1/m Σ(ŷᵢ−yᵢ). La mise à jour est W ← W − α∇W J. Tout est implémenté en NumPy, sans sklearn. »

> *Lancer ici la vidéo Manim (environ 45 secondes) — elle illustre la droite de régression, le coût MSE et la descente de gradient.*

### 06:10 – 07:30 | Entraînement (Diapo 6)
> « Nous entraînons avec α = 0,05 sur 1 500 itérations. Le coût passe de 7 274 598 à 132 880, avec une convergence rapide puis une stabilisation. Les coefficients les plus influents sont l'heure de pointe du soir, le week-end et la météo, ce qui est cohérent avec l'analyse exploratoire. Nous avons aussi testé une régularisation Ridge et une validation croisée 5-fold, qui confirment la stabilité du modèle. Je passe la parole à Imane. »

---

## Partie 4 — 07:30 → 10:00 | CHATAR Imane (CCN) — Diapos 7, 8 et 9

### 07:30 – 08:30 | Résultats (Diapo 7)
> « Bonjour, je m'appelle Imane CHATAR, je suis en CCN. Sur 9 640 observations de test jamais vues, notre modèle explique **93,49 %** de la variance, avec une RMSE de 507 véhicules/heure et une MAE de 322, contre 804 et 584 avant l'ajout des interactions heure × week-end. Ces métriques sont strictement identiques à sklearn.linear_model.LinearRegression, ce qui valide mathématiquement notre implémentation. En validation croisée 5-fold, le R² moyen est de 93,29 % ± 0,39 %. »

### 08:30 – 09:20 | Application (Diapo 8)
> « Nous avons déployé ces résultats dans une application Streamlit. L'utilisateur saisit une situation complète et obtient le volume prédit, la catégorie de circulation et la contribution de chaque variable. Nous visualisons aussi la carte de chaleur réelle heure × jour, l'impact de la météo et la comparaison des valeurs de régularisation. »

### 09:20 – 10:00 | Conclusion (Diapo 9)
> « Pour conclure : modèle de régression linéaire 100 % from scratch, données réelles de l'UCI, notebook exécuté, vidéo Manim et application interactive. R² de 93,49 %, résultats validés. Merci pour votre attention — nous sommes à votre disposition pour vos questions. »

---

## Astuces
* Si le temps est court : réduire la démonstration Streamlit à 30 secondes.
* Garder la vidéo Manim comme preuve visuelle des formules demandées.
* Chaque intervenant doit s'entraîner à respecter sa plage de 2 min 30.
