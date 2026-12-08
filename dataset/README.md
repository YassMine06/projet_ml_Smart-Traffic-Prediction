# 📁 Jeu de données RÉEL : Metro Interstate Traffic Volume (UCI)

## 📌 Source et citation

* **Origine :** UCI Machine Learning Repository — *Metro Interstate Traffic Volume*
* **Auteur :** Hogue, A. (2018), University of Minnesota
* **DOI :** https://doi.org/10.24432/C5X20J
* **Page officielle :** https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume
* **Archive brute :** `Metro_Interstate_Traffic_Volume.csv.gz` (conservée pour traçabilité)
* **Fichier exploité :** `traffic.csv` (version nettoyée et renommée produite par `prepare_dataset.py`)

## 📊 Présentation

Capteurs de l'**Interstate 94** à Minneapolis (Minnesota, USA), relevés **chaque heure d'octobre 2012 à septembre 2018** : **48 204 observations**, 9 colonnes sources. Ce jeu est utilisé dans de nombreux travaux de régression sur le trafic.

---

## 📋 Variables du fichier nettoyé `traffic.csv`

| Variable | Type | Description | Plage |
|---|---|---|---|
| **Date** | Date | Date de l'observation (AAAA-MM-JJ) | 2012-10-02 → 2018-09-30 |
| **Hour** | Entier | Heure de la journée | 0 - 23 |
| **DayOfWeek** | Entier | Jour de la semaine | 0 = lundi ... 6 = dimanche |
| **Month** | Entier | Mois de l'année | 1 - 12 |
| **IsHoliday** | Binaire | 1 si le jour est un jour férié_US, 0 sinon | {0, 1} |
| **Temp_C** | Flottant | Température convertie de Kelvin en °C | ~ -30 → 36 |
| **Rain_mm** | Flottant | Précipitations sur 1 h (mm), écrêtées à 20 | 0 - 20 |
| **Snow_mm** | Flottant | Neige sur 1 h (mm), écrêtée à 5 | 0 - 5 |
| **Clouds_pct** | Flottant | Nébulosité | 0 - 100 % |
| **Weather** | Catégoriel | Catégorie météo UCI (`weather_main`) | Clear, Clouds, Drizzle, Fog, Haze, Mist, Rain, Smoke, Snow, Squall, Thunderstorm |
| **TrafficVolume (cible)** | Entier | Nombre de véhicules par heure | 0 - 7 280 (moyenne 3 260) |

> La variable source `weather_description` (12 descriptions fines) est volontairement écartée au profit de `weather_main` (11 catégories) pour éviter la redondance.

---

## 🧹 Nettoyage appliqué par `prepare_dataset.py`

1. **Date** : parsing de `date_time` → `Date`, `Hour`, `DayOfWeek`, `Month`.
2. **Température** : conversion K → °C ; les valeurs `0 K` (erreurs capteur) sont remplacées par la médiane du mois.
3. **Précipitations** : valeurs extrêmes aberrantes (ex. 9 831 mm/h) écrêtées à 20 mm pour la pluie et 5 mm pour la neige.
4. **Jours fériés** : `holiday` (texte) → `IsHoliday` (0/1).
5. **Météo** : `weather_main` renommé `Weather`.
6. **Cible** : `traffic_volume` renommé `TrafficVolume`.

---

## 🔧 Variables dérivées par le modèle (`src/linear_regression.py`)

* `MorningRush` (7h–9h), `EveningRush` (16h–19h),
* `IsWeekend`, `IsMonday`, `IsFriday`, `IsSunday`,
* `IsRaining` (pluie > 0), `IsSnowing` (neige > 0),
* `TempHot` = max(0, T − 30), `TempCold` = max(0, −T),
* **24 interactions `HourWeekend_XX`** (heure × week-end) : le profil horaire diffère fortement selon le type de jour,
* encodage one-hot de `Hour`, `DayOfWeek`, `Weather` et `Month` (première modalité = référence),
* standardisation de l'ensemble des variables → **90 variables explicatives**.

---

## 📈 Motifs observés
1. Deux pointes quotidiennes : **7h–9h** et surtout **16h–19h**, du lundi au vendredi.
2. Volume très réduit la nuit, le week-end et les jours fériés.
3. Baisse notable lors de la neige, de la pluie et du brouillard.
4. Forte variabilité saisonnière et météorologique, typique de données réelles de capteurs.
