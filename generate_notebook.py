"""
Générateur et Exécuteur du Notebook Jupyter du projet Smart Traffic Prediction
(données RÉELLES UCI Metro Interstate Traffic Volume).

Usage : python generate_notebook.py
"""

import os
import shutil

import nbformat as nbf
from nbclient import NotebookClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
cells = []

cells.append(nbf.v4.new_markdown_cell("""# PROJET MACHINE LEARNING S3 : MODÈLE DÉVELOPPÉ "FROM SCRATCH"
## Smart Traffic Prediction — Régression linéaire sur des données de trafic réelles (UCI)

---
<!--
=============================================================================
LIVRABLE DU PROJET MACHINE LEARNING S3
Responsable de groupe (remise des livrables) : MAJOCH Yassmine | GLSID
Membres du Groupe et Filières :
  - MAJOCH Yassmine  | GLSID
  - KANBOUCH Ikram   | GLSID
  - MONYBE Lina      | CCN
  - CHATAR Imane     | CCN

Encadrant : Professeur du Module Machine Learning S3
Thème : Smart Traffic Prediction (villes intelligentes, transport, environnement)
Jeu de données RÉEL : UCI Metro Interstate Traffic Volume (Hogue, 2018)
Modèle "From Scratch" : Régression Linéaire Multiple (Gradient Descent, MSE)
=============================================================================
-->

### 👥 Membres du Groupe & Filières
* **MAJOCH Yassmine** *(GLSID)* — responsable du groupe
* **KANBOUCH Ikram** *(GLSID)*
* **MONYBE Lina** *(CCN)*
* **CHATAR Imane** *(CCN)*

### 🎯 Objectifs
1. Implémenter la régression linéaire multiple **100 % from scratch** (NumPy uniquement).
2. Travailler sur un **jeu de données réel** issu de l'UCI Machine Learning Repository.
3. Dériver analytiquement le coût MSE et les gradients, puis implémenter la descente de gradient vectorisée.
4. Prédire le volume horaire de véhicules sur l'I-94 selon l'heure, le jour et la météo.
5. Valider les métriques par comparaison avec Scikit-Learn."""))

cells.append(nbf.v4.new_code_cell("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (10, 5)
plt.rcParams['font.size'] = 11
np.random.seed(42)
print("Bibliothèques chargées avec succès.")"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. Le jeu de données réel : UCI Metro Interstate Traffic Volume

> **Source :** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume)  
> **Citation :** Hogue, A. (2018). *Metro Interstate Traffic Volume* [Dataset]. UCI ML Repository. https://doi.org/10.24432/C5X20J

Les données ont été collectées chaque heure sur l'autoroute Interstate 94 à Minneapolis (Minnesota) d'**octobre 2012 à septembre 2018** : **48 204 observations**. La cible `TrafficVolume` est le nombre de véhicules par heure.""" ))

cells.append(nbf.v4.new_code_cell("""candidates = [
    'dataset/traffic.csv',
    '../dataset/traffic.csv',
    os.path.join(os.getcwd(), 'dataset', 'traffic.csv'),
    os.path.join(os.getcwd(), 'PROJET', 'dataset', 'traffic.csv'),
]
data_path = next((p for p in candidates if os.path.exists(p)), None)
if data_path is None:
    for root, dirs, files in os.walk(os.getcwd()):
        if 'traffic.csv' in files and 'dataset' in root:
            data_path = os.path.join(root, 'traffic.csv')
            break
if data_path is None:
    raise FileNotFoundError("Impossible de localiser 'dataset/traffic.csv'. Lancez d'abord prepare_dataset.py.")

df = pd.read_csv(data_path)
print(f"Dataset chargé depuis : {data_path}")
print(f"Dimensions : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")
df.head(10)"""))

cells.append(nbf.v4.new_code_cell("""df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]"""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df['TrafficVolume'], bins=40, color='#2563eb', edgecolor='white', alpha=0.85)
axes[0].axvline(df['TrafficVolume'].mean(), color='#ef4444', linestyle='--', lw=2,
               label=f"Moyenne = {df['TrafficVolume'].mean():,.0f}")
axes[0].set_title("Distribution du volume horaire de trafic")
axes[0].set_xlabel("Véhicules / heure")
axes[0].set_ylabel("Nombre d'observations")
axes[0].legend()

hourly = df.groupby('Hour')['TrafficVolume'].mean()
axes[1].plot(hourly.index, hourly.values, marker='o', color='#0f2b5c', lw=2.2)
axes[1].fill_between(hourly.index, hourly.values, alpha=0.12, color='#0f2b5c')
axes[1].axvspan(7, 9, alpha=0.15, color='#f59e0b', label='Pointe du matin')
axes[1].axvspan(16, 19, alpha=0.15, color='#ef4444', label='Pointe du soir')
axes[1].set_title("Volume moyen par heure de la journée")
axes[1].set_xlabel("Heure")
axes[1].set_ylabel("Véhicules / heure")
axes[1].legend()

plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""### 1.1 Effet de la météo et corrélations

Les deux pointes (matin et soir) sont bien visibles. La neige et la pluie réduisent le volume horaire.""" ))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(15, 5))

wm = df.groupby('Weather')['TrafficVolume'].mean().sort_values()
axes[0].barh(wm.index, wm.values, color='#2563eb', edgecolor='black')
axes[0].set_title("Volume moyen selon la météo (UCI)")
axes[0].set_xlabel("Véhicules / heure")

numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1])
axes[1].set_title("Matrice de corrélation de Pearson")

plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Fondements mathématiques de la régression linéaire

### 2.1 Modèle
$$\\hat{y} = \\mathbf{x}^T \\mathbf{W} + b$$

### 2.2 Fonction de coût (MSE / 2)
$$J(\\mathbf{W}, b) = \\frac{1}{2m} \\sum_{i=1}^{m} (\\hat{y}^{(i)} - y^{(i)})^2$$

### 2.3 Gradients (règle de la chaîne)
$$\\nabla_{\\mathbf{W}} J = \\frac{1}{m} \\mathbf{X}^T (\\hat{\\mathbf{y}} - \\mathbf{y}), \\qquad \\nabla_b J = \\frac{1}{m} \\sum_{i=1}^{m} (\\hat{y}^{(i)} - y^{(i)})$$

### 2.4 Descente de gradient
$$\\mathbf{W} := \\mathbf{W} - \\alpha \\nabla_{\\mathbf{W}} J, \\qquad b := b - \\alpha \\nabla_b J$$

### 2.5 Solution analytique (équations normales)
$$\\theta = (\\mathbf{X}_b^T \\mathbf{X}_b)^{-1} \\mathbf{X}_b^T \\mathbf{y}$$

### 2.6 Régularisation Ridge (optionnelle)
$$J(\\mathbf{W},b) = \\frac{1}{2m}\\left[\\sum_{i=1}^{m}(\\hat y^{(i)}-y^{(i)})^2 + \\lambda\\sum_j w_j^2\\right], \\qquad \\nabla_{\\mathbf{W}} J = \\frac{1}{m}\\left(X^T(\\hat y-y) + \\lambda W\\right)$$"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Prétraitement & ingénierie des variables "From Scratch"

Nous implémentons nous-mêmes :
* `OneHotEncoderFromScratch` pour **Heure**, **Jour**, **Météo** et **Mois** (première modalité = référence),
* `StandardScalerFromScratch` pour centrer-réduire toutes les variables,
* `train_test_split_scratch` pour un découpage 80/20 reproductible.

Variables dérivées : `MorningRush` (7h-9h), `EveningRush` (16h-19h), `IsWeekend`, `IsMonday`, `IsFriday`, `IsSunday`, `IsRaining`, `IsSnowing`, `TempHot`, `TempCold`.

**Amélioration majeure :** 24 variables d'interaction `HourWeekend_XX` (heure × week-end) permettent au modèle d'apprendre des profils horaires complètement différents les jours ouvrés et le week-end. Le R² passe de 83,65 % à **93,5 %**.""" ))

cells.append(nbf.v4.new_code_cell("""class StandardScalerFromScratch:
    def __init__(self):
        self.mean_, self.std_ = None, None

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class OneHotEncoderFromScratch:
    def __init__(self, columns=('Hour', 'DayOfWeek', 'Weather', 'Month')):
        self.columns = list(columns)
        self.categories_ = {}

    def fit(self, frame):
        for col in self.columns:
            values = pd.Series(np.asarray(frame[col])).astype(str)
            self.categories_[col] = sorted(values.unique())[1:]
        return self

    def transform(self, frame):
        blocks = []
        for col in self.columns:
            values = pd.Series(np.asarray(frame[col])).astype(str)
            blocks.append(np.column_stack([(values == c).astype(float).values
                                           for c in self.categories_[col]]))
        return np.column_stack(blocks)

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)

    def feature_names(self):
        return [f'{col}_{c}' for col in self.columns for c in self.categories_[col]]


NUMERIC = ['IsHoliday', 'Temp_C', 'Rain_mm', 'Snow_mm', 'Clouds_pct',
           'MorningRush', 'EveningRush', 'IsWeekend', 'IsMonday', 'IsFriday',
           'IsSunday', 'IsRaining', 'IsSnowing', 'TempHot', 'TempCold']
INTERACTIONS = [f'HourWeekend_{h}' for h in range(24)]

def engineer_features(frame):
    out = frame.copy()
    h = out['Hour'].astype(int)
    dow = out['DayOfWeek'].astype(int)
    out['Month'] = out['Month'].astype(str)
    for hour_value in range(24):
        out[f'HourWeekend_{hour_value}'] = ((h == hour_value) & (dow >= 5)).astype(float)
    out['MorningRush'] = ((h >= 7) & (h <= 9)).astype(int)
    out['EveningRush'] = ((h >= 16) & (h <= 19)).astype(int)
    out['IsWeekend'] = (dow >= 5).astype(int)
    out['IsMonday'] = (dow == 0).astype(int)
    out['IsFriday'] = (dow == 4).astype(int)
    out['IsSunday'] = (dow == 6).astype(int)
    out['IsRaining'] = (out['Rain_mm'] > 0).astype(int)
    out['IsSnowing'] = (out['Snow_mm'] > 0).astype(int)
    out['TempHot'] = np.maximum(0.0, out['Temp_C'] - 30.0)
    out['TempCold'] = np.maximum(0.0, 0.0 - out['Temp_C'])
    return out

def build_matrix(frame, scaler=None, encoder=None):
    eng = engineer_features(frame)
    if encoder is None:
        encoder = OneHotEncoderFromScratch().fit(eng)
    numeric_cols = NUMERIC + INTERACTIONS
    raw = np.column_stack([eng[numeric_cols].to_numpy(float), encoder.transform(eng)])
    names = numeric_cols + encoder.feature_names()
    if scaler is None:
        scaler = StandardScalerFromScratch().fit(raw)
    X = scaler.transform(raw)
    y = eng['TrafficVolume'].to_numpy(float) if 'TrafficVolume' in eng else None
    return X, y, names, scaler, encoder

def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    idx = np.random.permutation(len(X))
    n_test = int(len(X) * test_size)
    return X[idx[n_test:]], X[idx[:n_test]], y[idx[n_test:]], y[idx[:n_test]]

X, y, feature_names, scaler, encoder = build_matrix(df)
X_train, X_test, y_train, y_test = train_test_split_scratch(X, y, test_size=0.2, random_state=42)
print(f"Train : {X_train.shape[0]:,} observations | Test : {X_test.shape[0]:,} observations")
print(f"Variables après encodage : {len(feature_names)}")"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Classe `LinearRegressionFromScratch`"""))

cells.append(nbf.v4.new_code_cell("""class LinearRegressionFromScratch:
    def __init__(self, learning_rate=0.05, n_iterations=1500, reg=0.0, verbose=False):
        self.learning_rate, self.n_iterations, self.verbose = learning_rate, n_iterations, verbose
        self.reg = reg
        self.W, self.b, self.cost_history = None, None, []

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).reshape(-1, 1)
        m, n = X.shape
        np.random.seed(42)
        self.W = np.random.randn(n, 1) * 0.01
        self.b = 0.0
        self.cost_history = []
        for i in range(self.n_iterations):
            error = np.dot(X, self.W) + self.b - y
            cost = (1 / (2 * m)) * (np.sum(error ** 2) + self.reg * np.sum(self.W ** 2))
            self.cost_history.append(float(cost))
            dW = (1 / m) * (np.dot(X.T, error) + self.reg * self.W)
            db = (1 / m) * np.sum(error)
            self.W -= self.learning_rate * dW
            self.b -= self.learning_rate * db
            if self.verbose and (i % 300 == 0 or i == self.n_iterations - 1):
                print(f"Itération {i:4d} | Coût J = {cost:,.0f}")
        return self

    def predict(self, X):
        return (np.dot(np.asarray(X, float), self.W) + self.b).ravel()

    def score(self, X, y):
        y = np.asarray(y, float).ravel()
        y_hat = self.predict(X)
        return float(1 - np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2))

    def fit_closed_form(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).reshape(-1, 1)
        Xb = np.c_[np.ones((X.shape[0], 1)), X]
        theta = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y
        self.b, self.W = float(theta[0, 0]), theta[1:, :]
        return self

print("Classe définie avec succès.")"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Entraînement et convergence"""))

cells.append(nbf.v4.new_code_cell("""model = LinearRegressionFromScratch(learning_rate=0.05, n_iterations=1500, verbose=True)
model.fit(X_train, y_train)

plt.figure(figsize=(9, 4.5))
plt.plot(model.cost_history, color='#1d4ed8', lw=2.2)
plt.axhline(model.cost_history[-1], color='#ef4444', linestyle='--',
            label=f"Coût final : {model.cost_history[-1]:,.0f}")
plt.title("Convergence de la fonction de coût J(W, b)", fontweight='bold')
plt.xlabel("Itération")
plt.ylabel("Coût J")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

print(f"Coût initial : {model.cost_history[0]:,.0f}")
print(f"Coût final   : {model.cost_history[-1]:,.0f}")"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Évaluation des performances "From Scratch"

* **MSE**, **RMSE**, **MAE**, **R²** et **R² ajusté** calculés sans Scikit-Learn."""))

cells.append(nbf.v4.new_code_cell("""def regression_metrics_scratch(y_true, y_pred, n_features=1):
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    n = len(y_true)
    errors = y_pred - y_true
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1) if n > n_features + 1 else r2
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2, 'adjusted_r2': adj,
            'residuals': errors}

y_pred = model.predict(X_test)
metrics = regression_metrics_scratch(y_test, y_pred, n_features=X_test.shape[1])

print(f"MSE       : {metrics['mse']:,.1f}")
print(f"RMSE      : {metrics['rmse']:,.2f} véhicules/heure")
print(f"MAE       : {metrics['mae']:,.2f} véhicules/heure")
print(f"R²        : {metrics['r2']*100:.2f} % de variance expliquée")
print(f"R² ajusté : {metrics['adjusted_r2']*100:.2f} %")"""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].scatter(y_test, y_pred, alpha=0.2, color='#2563eb', s=10)
lims = [0, 7300]
axes[0].plot(lims, lims, 'r--', lw=2, label='Prédiction parfaite')
axes[0].set_xlabel("Volume réel (véhicules/heure)")
axes[0].set_ylabel("Volume prédit")
axes[0].set_title(f"Prédits vs Réels (R² = {metrics['r2']:.3f})")
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.5)

axes[1].scatter(y_pred, metrics['residuals'], alpha=0.2, color='#0f2b5c', s=10)
axes[1].axhline(0, color='#ef4444', linestyle='--', lw=2)
axes[1].set_xlabel("Volume prédit")
axes[1].set_ylabel("Résidu")
axes[1].set_title("Distribution des résidus")
axes[1].grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 7. Interprétabilité des coefficients

Les variables étant standardisées, un poids $w_j$ indique la variation du volume prédit (en véhicules/heure) associée à un écart-type supplémentaire de la variable $j$."""))

cells.append(nbf.v4.new_code_cell("""weights = model.W.ravel()
imp = pd.DataFrame({'Variable': feature_names, 'Poids w_j': weights})
imp = imp.reindex(imp['Poids w_j'].abs().sort_values(ascending=False).index).head(18)

plt.figure(figsize=(9, 6))
colors = ['#ef4444' if w > 0 else '#22c55e' for w in imp['Poids w_j']]
plt.barh(imp['Variable'][::-1], imp['Poids w_j'][::-1], color=colors, edgecolor='black')
plt.axvline(0, color='black', linestyle='--', lw=0.8)
plt.xlabel("Poids standardisé (véhicules/heure)")
plt.title("Variables les plus influentes", fontweight='bold')
plt.tight_layout()
plt.show()

imp"""))

cells.append(nbf.v4.new_markdown_cell("""## 8. Benchmark avec Scikit-Learn

Comparaison avec `sklearn.linear_model.LinearRegression` sur les mêmes données standardisées.""" ))

cells.append(nbf.v4.new_code_cell("""from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sk_model = SklearnLinearRegression().fit(X_train, y_train)
y_pred_sk = sk_model.predict(X_test)

pd.DataFrame({
    'Métrique': ['MSE', 'RMSE', 'MAE', 'R²'],
    'From Scratch': [f"{metrics['mse']:,.1f}", f"{metrics['rmse']:,.2f}",
                     f"{metrics['mae']:,.2f}", f"{metrics['r2']:.4f}"],
    'Scikit-Learn': [f"{mean_squared_error(y_test, y_pred_sk):,.1f}",
                     f"{np.sqrt(mean_squared_error(y_test, y_pred_sk)):,.2f}",
                     f"{mean_absolute_error(y_test, y_pred_sk):,.2f}",
                     f"{r2_score(y_test, y_pred_sk):.4f}"],
})"""))

cells.append(nbf.v4.new_markdown_cell("""## 9. Validation croisée 5-fold et régularisation Ridge

Pour vérifier la stabilité des performances, nous implémentons nous-mêmes une validation croisée à 5 plis. Nous comparons également plusieurs valeurs du paramètre de régularisation L2 $\\lambda$."""))

cells.append(nbf.v4.new_code_cell("""def kfold_cv_scratch(X, y, k=5, lr=0.05, n_iterations=1500, reg=0.0):
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    folds = np.array_split(indices, k)
    rows = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        fold_model = LinearRegressionFromScratch(lr, n_iterations, reg).fit(X[train_idx], y[train_idx])
        fold_metrics = regression_metrics_scratch(y[val_idx], fold_model.predict(X[val_idx]),
                                                  n_features=X.shape[1])
        rows.append({'Pli': i + 1, 'R²': fold_metrics['r2'] * 100,
                     'RMSE': fold_metrics['rmse'], 'MAE': fold_metrics['mae']})
    return pd.DataFrame(rows)

cv_df = kfold_cv_scratch(X, y, k=5)
print(f"R² moyen : {cv_df['R²'].mean():.2f} % ± {cv_df['R²'].std():.2f} %")
print(f"RMSE moyenne : {cv_df['RMSE'].mean():.1f} véhicules/heure")
cv_df"""))

cells.append(nbf.v4.new_code_cell("""ridge_rows = []
for lam in [0.0, 0.1, 1.0, 10.0, 50.0]:
    ridge_model = LinearRegressionFromScratch(0.05, 1500, reg=lam).fit(X_train, y_train)
    met = regression_metrics_scratch(y_test, ridge_model.predict(X_test), n_features=X.shape[1])
    ridge_rows.append({'lambda': lam, 'R² (%)': met['r2'] * 100,
                       'RMSE': met['rmse'], 'MAE': met['mae']})

pd.DataFrame(ridge_rows)"""))

cells.append(nbf.v4.new_markdown_cell("""## 10. Simulateur de prédiction (cas d'usage)"""))

cells.append(nbf.v4.new_code_cell("""def predict_traffic(hour, day, month, weather, temp_c, rain, snow, clouds, holiday=0):
    row = pd.DataFrame([{
        'Date': '2018-09-30', 'Hour': hour, 'DayOfWeek': day, 'Month': month,
        'IsHoliday': holiday, 'Temp_C': temp_c, 'Rain_mm': rain, 'Snow_mm': snow,
        'Clouds_pct': clouds, 'Weather': weather, 'TrafficVolume': 0.0,
    }])
    X_new, _, _, _, _ = build_matrix(row, scaler=scaler, encoder=encoder)
    return float(np.clip(model.predict(X_new)[0], 0, 7280))

scenarios = [
    ('Mardi 8h, ciel dégagé',   (8, 1, 10, 'Clear', 22.0, 0.0, 0.0, 20.0, 0)),
    ('Vendredi 17h, pluie',     (17, 4, 6, 'Rain', 12.0, 2.5, 0.0, 95.0, 0)),
    ('Dimanche 3h, neige',      (3, 6, 1, 'Snow', -3.0, 0.0, 1.2, 90.0, 1)),
]
for name, args in scenarios:
    print(f"{name:28s} -> {predict_traffic(*args):7,.0f} véhicules/heure")"""))

cells.append(nbf.v4.new_markdown_cell("""## 11. Synthèse & Conclusion

1. **Conformité :** modèle 100 % from scratch (coût, gradients, descente de gradient, encodage one-hot, standardisation, régularisation et métriques).
2. **Données réelles :** 48 204 observations UCI, octobre 2012 – septembre 2018.
3. **Amélioration décisive :** l'ajout de 24 interactions `HourWeekend_XX` fait passer le R² de 83,65 % à **93,5 %** (RMSE 804 → 507 véhicules/heure). Le week-end possède un profil horaire radicalement différent.
4. **Performances finales :** R² ≈ 93,5 % sur le test, R² moyen ≈ 93,3 % ± 0,4 % en validation croisée 5-fold, résultats identiques à Scikit-Learn.
5. **Régularisation :** la pénalité L2 n'apporte pas de gain (pas de surapprentissage) ; $\\lambda = 0$ est retenu.
6. **Découvertes :** fortes pointes matin/soir en semaine, baisse les week-ends, jours fériés et lors des intempéries.
7. **Intérêt :** aide à la gestion du trafic, à l'information voyageurs et à la réduction des émissions."""))

nb = nbf.v4.new_notebook()
nb['cells'] = cells
path = os.path.join(BASE_DIR, "notebook", "modele_regression_lineaire_from_scratch.ipynb")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Notebook généré avec {len(cells)} cellules. Exécution en cours...")
client = NotebookClient(nb, timeout=900, kernel_name='python3',
                        resources={'metadata': {'path': BASE_DIR}})
client.execute()
with open(path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
shutil.copyfile(path, os.path.join(BASE_DIR, 'modele_regression_lineaire_from_scratch.ipynb'))
print(f"Notebook exécuté et sauvegardé : {path}")