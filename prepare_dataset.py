"""
Préparation du jeu de données RÉEL : Metro Interstate Traffic Volume (UCI).

Source officielle :
    https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume
Citation :
    Hogue, A. (2018). Metro Interstate Traffic Volume [Dataset].
    UCI Machine Learning Repository. https://doi.org/10.24432/C5X20J

Le script télécharge l'archive CSV (si nécessaire), nettoie les données et produit
'dataset/traffic.csv' avec des libellés français et des variables dérivées exploitables.

Usage :
    python prepare_dataset.py
"""

import gzip
import os
import shutil
import urllib.request

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
SOURCE_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "00492/Metro_Interstate_Traffic_Volume.csv.gz")
RAW_GZ = os.path.join(DATASET_DIR, "Metro_Interstate_Traffic_Volume.csv.gz")
OUTPUT = os.path.join(DATASET_DIR, "traffic.csv")


def download_source():
    if not os.path.exists(RAW_GZ):
        print(f"Téléchargement de la source UCI : {SOURCE_URL}")
        urllib.request.urlretrieve(SOURCE_URL, RAW_GZ)
    return RAW_GZ


def prepare() -> pd.DataFrame:
    path = download_source()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = pd.read_csv(f)

    df = raw.copy()

    # 1. Date et variables temporelles
    dt = pd.to_datetime(df["date_time"])
    df["Date"] = dt.dt.strftime("%Y-%m-%d")
    df["Hour"] = dt.dt.hour.astype(int)
    df["DayOfWeek"] = dt.dt.dayofweek.astype(int)   # 0 = lundi ... 6 = dimanche
    df["Month"] = dt.dt.month.astype(int)

    # 2. Température : Kelvin -> Celsius. Les valeurs 0 K sont des erreurs de capteur.
    temp = df["temp"].replace(0.0, np.nan)
    df["Temp_C"] = temp - 273.15
    monthly_median = df.groupby("Month")["Temp_C"].transform("median")
    df["Temp_C"] = df["Temp_C"].fillna(monthly_median).fillna(df["Temp_C"].median())

    # 3. Précipitations : valeurs extrêmes aberrantes -> écrêtage documenté
    df["Rain_mm"] = df["rain_1h"].clip(upper=20.0)
    df["Snow_mm"] = df["snow_1h"].clip(upper=5.0)
    df["Clouds_pct"] = df["clouds_all"].astype(float)

    # 4. Jours fériés et météo
    df["IsHoliday"] = df["holiday"].notna().astype(int)
    df["Weather"] = df["weather_main"].astype(str)

    # 5. Cible : volume de véhicules par heure
    df["TrafficVolume"] = df["traffic_volume"].astype(float)

    cleaned = df[[
        "Date", "Hour", "DayOfWeek", "Month", "IsHoliday",
        "Temp_C", "Rain_mm", "Snow_mm", "Clouds_pct", "Weather", "TrafficVolume"
    ]].copy()

    # Arrondi pour un fichier lisible
    for col in ["Temp_C", "Rain_mm", "Snow_mm", "Clouds_pct"]:
        cleaned[col] = cleaned[col].round(2)

    return cleaned


if __name__ == "__main__":
    df = prepare()
    os.makedirs(DATASET_DIR, exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8")

    print(f"Jeu de données RÉEL préparé : {OUTPUT}")
    print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print(f"Période    : {df['Date'].min()} -> {df['Date'].max()}")
    print(f"Volume moyen : {df['TrafficVolume'].mean():.0f} véhicules/heure")
    print()
    print(df.head(10).to_string(index=False))
