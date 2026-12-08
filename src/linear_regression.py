"""
Module : Linear Regression From Scratch
Auteurs : Projet Machine Learning S3 - Smart Traffic Prediction (données UCI réelles)
Description :
    Implémentation complète "from scratch" de la régression linéaire multiple,
    du StandardScaler, d'un encodeur one-hot multi-colonnes, du découpage
    train/test et des métriques de régression, sans utiliser les classes
    d'apprentissage de Scikit-Learn.
"""

import numpy as np
import pandas as pd

# Variables numériques utilisées par le modèle (l'heure et le jour sont encodés en one-hot)
NUMERIC_FEATURES = [
    "Month",
    "IsHoliday",
    "Temp_C",
    "Rain_mm",
    "Snow_mm",
    "Clouds_pct",
    "MorningRush",
    "EveningRush",
    "IsWeekend",
    "IsMonday",
    "IsFriday",
    "IsSunday",
    "IsRaining",
    "IsSnowing",
    "TempHot",
    "TempCold",
]

# Interactions heure × week-end : captent des profils horaires très différents
INTERACTION_FEATURES = [f"HourWeekend_{h}" for h in range(24)]

# Variables catégorielles encodées en one-hot (première modalité = référence)
CATEGORICAL_FEATURES = ["Hour", "DayOfWeek", "Weather", "Month"]

DAY_NAMES = {0: "Lundi", 1: "Mardi", 2: "Mercredi", 3: "Jeudi",
             4: "Vendredi", 5: "Samedi", 6: "Dimanche"}

FEATURE_LABELS = {
    "Month": "Mois de l'année",
    "IsHoliday": "Jour férié",
    "Temp_C": "Température (°C)",
    "Rain_mm": "Pluie (mm/h)",
    "Snow_mm": "Neige (mm/h)",
    "Clouds_pct": "Nébulosité (%)",
    "MorningRush": "Heure de pointe (matin)",
    "EveningRush": "Heure de pointe (soir)",
    "IsWeekend": "Week-end",
    "IsMonday": "Lundi",
    "IsFriday": "Vendredi",
    "IsSunday": "Dimanche",
    "IsRaining": "Présence de pluie",
    "IsSnowing": "Présence de neige",
    "TempHot": "Chaleur extrême (> 30°C)",
    "TempCold": "Froid extrême (< 0°C)",
    "Month_2": "Mois : Février", "Month_3": "Mois : Mars", "Month_4": "Mois : Avril",
    "Month_5": "Mois : Mai", "Month_6": "Mois : Juin", "Month_7": "Mois : Juillet",
    "Month_8": "Mois : Août", "Month_9": "Mois : Septembre", "Month_10": "Mois : Octobre",
    "Month_11": "Mois : Novembre", "Month_12": "Mois : Décembre",
    "Weather_Clear": "Météo : Ciel dégagé",
    "Weather_Clouds": "Météo : Nuageux",
    "Weather_Drizzle": "Météo : Bruine",
    "Weather_Fog": "Météo : Brouillard",
    "Weather_Haze": "Météo : Brume",
    "Weather_Mist": "Météo : Bruine fine",
    "Weather_Rain": "Météo : Pluie",
    "Weather_Smoke": "Météo : Fumée",
    "Weather_Snow": "Météo : Neige",
    "Weather_Squall": "Météo : Bourrasque",
    "Weather_Thunderstorm": "Météo : Orage",
}


def feature_label(name):
    """Libellé lisible d'une variable (gère les colonnes one-hot et d'interaction)."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("HourWeekend_"):
        return f"Heure {int(name.split('_')[1]):02d}h × week-end"
    if name.startswith("Hour_"):
        return f"Heure : {int(name.split('_')[1]):02d}h"
    if name.startswith("DayOfWeek_"):
        return f"Jour : {DAY_NAMES.get(int(name.split('_')[1]), '?')}"
    return name


class StandardScalerFromScratch:
    """Centrage-réduction : z = (x - mu) / sigma."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled):
        X_scaled = np.asarray(X_scaled, dtype=np.float64)
        return (X_scaled * self.std_) + self.mean_


class OneHotEncoderFromScratch:
    """
    Encodage one-hot multi-colonnes avec suppression de la première modalité
    (utilisée comme référence) pour éviter la collinéarité parfaite.
    """

    def __init__(self, columns=CATEGORICAL_FEATURES):
        self.columns = list(columns)
        self.categories_ = {}

    def fit(self, frame):
        for col in self.columns:
            values = pd.Series(np.asarray(frame[col])).astype(str)
            self.categories_[col] = sorted(values.unique())[1:]
        return self

    def transform(self, frame):
        if not self.categories_:
            raise RuntimeError("Le encodeur doit être entraîné avec fit() avant transform().")
        blocks = []
        for col in self.columns:
            values = pd.Series(np.asarray(frame[col])).astype(str)
            blocks.append(np.column_stack(
                [(values == c).astype(float).values for c in self.categories_[col]]
            ))
        return np.column_stack(blocks)

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)

    def feature_names(self):
        names = []
        for col in self.columns:
            names.extend([f"{col}_{c}" for c in self.categories_[col]])
        return names


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crée les variables dérivées qui rendent le problème linéairement modélisable."""
    out = df.copy()
    h = out["Hour"].astype(int)
    dow = out["DayOfWeek"].astype(int)

    out["Hour"] = h
    out["DayOfWeek"] = dow
    out["Month"] = out["Month"].astype(str)
    # Profils horaires différents les week-ends (interaction captée par une variable dédiée)
    for hour_value in range(24):
        out[f"HourWeekend_{hour_value}"] = ((h == hour_value) & (dow >= 5)).astype(float)
    out["MorningRush"] = ((h >= 7) & (h <= 9)).astype(int)
    out["EveningRush"] = ((h >= 16) & (h <= 19)).astype(int)
    out["IsWeekend"] = (dow >= 5).astype(int)
    out["IsMonday"] = (dow == 0).astype(int)
    out["IsFriday"] = (dow == 4).astype(int)
    out["IsSunday"] = (dow == 6).astype(int)
    out["IsRaining"] = (out["Rain_mm"] > 0).astype(int)
    out["IsSnowing"] = (out["Snow_mm"] > 0).astype(int)
    out["TempHot"] = np.maximum(0.0, out["Temp_C"] - 30.0)
    out["TempCold"] = np.maximum(0.0, 0.0 - out["Temp_C"])
    out["IsHoliday"] = out["IsHoliday"].astype(int)
    return out


def build_feature_matrix(df, scaler=None, encoder=None, return_objects=False):
    """
    Construit la matrice X (n, d) et la cible y (volume de véhicules/heure).

    Les objets `scaler` / `encoder` entraînés sur le train set peuvent être
    réutilisés pour le test set ou une nouvelle prédiction.
    """
    engineered = engineer_features(df)

    if encoder is None:
        encoder = OneHotEncoderFromScratch().fit(engineered)
    categorical = encoder.transform(engineered)

    numeric_cols = NUMERIC_FEATURES + INTERACTION_FEATURES
    numeric = engineered[numeric_cols].to_numpy(dtype=np.float64)
    X_raw = np.column_stack([numeric, categorical])
    feature_names = numeric_cols + encoder.feature_names()

    if scaler is None:
        scaler = StandardScalerFromScratch().fit(X_raw)
    X = scaler.transform(X_raw)

    y = engineered["TrafficVolume"].to_numpy(dtype=np.float64) if "TrafficVolume" in engineered else None

    if return_objects:
        return X, y, feature_names, scaler, encoder
    return X, y, feature_names


class LinearRegressionFromScratch:
    """
    Régression linéaire multiple optimisée par descente de gradient batch.

        y_hat = X . W + b
        J(W, b) = (1 / 2m) * sum( (y_hat_i - y_i)^2 )
        dW = (1/m) * X.T . (y_hat - y) ; db = (1/m) * sum(y_hat - y)
        W := W - alpha * dW ; b := b - alpha * db
    """

    def __init__(self, learning_rate=0.05, n_iterations=1500, reg=0.0, verbose=False):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.reg = reg  # régularisation L2 (Ridge) : 0 = régression linéaire standard
        self.verbose = verbose
        self.W = None
        self.b = None
        self.cost_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        m, n_features = X.shape

        np.random.seed(42)
        self.W = np.random.randn(n_features, 1) * 0.01
        self.b = 0.0
        self.cost_history = []

        for i in range(self.n_iterations):
            y_hat = np.dot(X, self.W) + self.b
            error = y_hat - y
            cost = (1.0 / (2.0 * m)) * (np.sum(error ** 2) + self.reg * np.sum(self.W ** 2))
            self.cost_history.append(float(cost))

            dW = (1.0 / m) * (np.dot(X.T, error) + self.reg * self.W)
            db = (1.0 / m) * np.sum(error)
            self.W -= self.learning_rate * dW
            self.b -= self.learning_rate * db

            if self.verbose and (i % max(1, self.n_iterations // 10) == 0
                                 or i == self.n_iterations - 1):
                print(f"Itération {i:5d}/{self.n_iterations} | Coût J = {cost:.2f}")

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (np.dot(X, self.W) + self.b).ravel()

    def score(self, X, y):
        """Coefficient de détermination R²."""
        y = np.asarray(y, dtype=np.float64).ravel()
        y_hat = self.predict(X)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    def fit_closed_form(self, X, y):
        """Solution analytique (équations normales) pour validation mathématique."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        X_b = np.c_[np.ones((X.shape[0], 1)), X]
        theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
        self.b = float(theta[0, 0])
        self.W = theta[1:, :]
        return self


def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    """Découpage pseudo-aléatoire reproductible en ensembles train / test."""
    np.random.seed(random_state)
    m = len(X)
    indices = np.random.permutation(m)
    test_count = int(m * test_size)
    test_idx, train_idx = indices[:test_count], indices[test_count:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def regression_metrics_scratch(y_true, y_pred, n_features=1):
    """MSE, RMSE, MAE, R² et R² ajusté calculés sans Scikit-Learn."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    n = len(y_true)
    errors = y_pred - y_true
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adjusted_r2 = (1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)
                   if n - n_features - 1 > 0 else r2)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "adjusted_r2": adjusted_r2,
        "residuals": errors,
    }


def k_fold_cross_validation_scratch(X, y, k=5, learning_rate=0.05,
                                    n_iterations=1500, reg=0.0, random_state=42):
    """
    Validation croisée k-fold implémentée from scratch.
    Retourne les métriques par pli ainsi que les moyennes ± écarts-types.
    """
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64).ravel()
    np.random.seed(random_state)
    indices = np.random.permutation(len(X))
    folds = np.array_split(indices, k)
    results = []

    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        model = LinearRegressionFromScratch(learning_rate=learning_rate,
                                            n_iterations=n_iterations, reg=reg)
        model.fit(X[train_idx], y[train_idx])
        metrics = regression_metrics_scratch(y[val_idx], model.predict(X[val_idx]),
                                             n_features=X.shape[1])
        results.append({
            "fold": i + 1,
            "r2": metrics["r2"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
        })

    summary = {
        "folds": results,
        "mean_r2": float(np.mean([r["r2"] for r in results])),
        "std_r2": float(np.std([r["r2"] for r in results])),
        "mean_rmse": float(np.mean([r["rmse"] for r in results])),
        "std_rmse": float(np.std([r["rmse"] for r in results])),
        "mean_mae": float(np.mean([r["mae"] for r in results])),
    }
    return summary
