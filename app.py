"""
Projet Machine Learning - Semestre 3
Modèle : Régression Linéaire développé "from scratch"
Application : Smart Traffic Prediction - Prédiction du volume de trafic (données UCI réelles)
"""

# =============================================================================
# PROJET MACHINE LEARNING S3 — SMART TRAFFIC PREDICTION
# Responsable de groupe (remise des livrables) : MAJOCH Yassmine | GLSID
# Membres du groupe et filières :
#   - MAJOCH Yassmine  | GLSID
#   - KANBOUCH Ikram   | GLSID
#   - MONYBE Lina      | CCN
#   - CHATAR Imane     | CCN
# Encadrant : Professeur du Module Machine Learning S3
# =============================================================================

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.linear_regression import (
    LinearRegressionFromScratch,
    build_feature_matrix,
    fit_preprocessor,
    split_indices,
    prepare_training,
    regression_metrics_scratch,
    k_fold_cross_validation_scratch,
    feature_label,
    DAY_NAMES,
    INTERACTION_FEATURES,
)

st.set_page_config(
    page_title="Projet ML S3 - Smart Traffic Prediction",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; color:#1e293b; }
    .academic-header { border-bottom:2px solid #0f2b5c; padding-bottom:12px; margin-bottom:22px; }
    .academic-header h1 { font-size:1.85rem; font-weight:700; color:#0f2b5c; margin:0 0 6px 0; }
    .academic-header p { color:#475569; font-size:0.95rem; margin:0; }
    .stat-box { background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:14px 18px; margin-bottom:15px; }
    .stat-label { font-size:0.8rem; color:#64748b; text-transform:uppercase; font-weight:600; letter-spacing:0.5px; }
    .stat-value { font-size:1.5rem; font-weight:700; color:#0f2b5c; margin-top:4px; }
    .result-box-fluent { background:#f0fdf4; border:1px solid #bbf7d0; border-left:4px solid #16a34a; padding:16px 20px; border-radius:6px; margin-bottom:15px; }
    .result-box-moderate { background:#fefce8; border:1px solid #fef08a; border-left:4px solid #ca8a04; padding:16px 20px; border-radius:6px; margin-bottom:15px; }
    .result-box-dense { background:#fff7ed; border:1px solid #fed7aa; border-left:4px solid #ea580c; padding:16px 20px; border-radius:6px; margin-bottom:15px; }
    .result-box-jam { background:#fff1f2; border:1px solid #fecdd3; border-left:4px solid #e11d48; padding:16px 20px; border-radius:6px; margin-bottom:15px; }
    .note-box { background:#f8fafc; border-left:3px solid #3b82f6; padding:12px 16px; font-size:0.92rem; color:#334155; margin:15px 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset():
    data_path = os.path.join(BASE_DIR, "dataset", "traffic.csv")
    return pd.read_csv(data_path)


@st.cache_resource
def get_trained_models(lr, n_iter, reg):
    """Pipeline complet SANS FUITTE : split des indices avant l'ajustement du
    scaler et de l'encodeur (voir src.linear_regression.prepare_training)."""
    df = load_dataset()
    R = prepare_training(df, test_size=0.2, random_state=42,
                         learning_rate=lr, n_iterations=n_iter, reg=reg)

    model_scratch = R["model"]
    model_sklearn = SklearnLinearRegression().fit(R["X_train"], R["y_train"])

    return (model_scratch, model_sklearn, R["scaler"], R["encoder"], R["feature_names"],
            R["X_train"], R["X_test"], R["y_train"], R["y_test"])


@st.cache_data(show_spinner="Validation croisée 5-fold en cours…")
def get_cv_results(lr, n_iter, reg):
    # k-fold réajuste le préprocesseur à chaque pli sur son propre train
    df = load_dataset()
    return k_fold_cross_validation_scratch(df, k=5, learning_rate=lr,
                                           n_iterations=n_iter, reg=reg)


@st.cache_data(show_spinner="Comparaison des régularisations en cours…")
def get_ridge_comparison(lr, n_iter):
    df = load_dataset()
    train_idx, test_idx = split_indices(len(df), test_size=0.2, random_state=42)
    encoder, scaler = fit_preprocessor(df, train_idx)
    X, y, _ = build_feature_matrix(df, scaler=scaler, encoder=encoder)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    rows = []
    for reg in [0.0, 0.1, 1.0, 10.0, 50.0]:
        m = LinearRegressionFromScratch(learning_rate=lr, n_iterations=n_iter, reg=reg)
        m.fit(X_train, y_train)
        mm = regression_metrics_scratch(y_test, m.predict(X_test), n_features=X.shape[1])
        rows.append({"Régularisation λ": reg, "R²": mm["r2"] * 100,
                     "RMSE": mm["rmse"], "MAE": mm["mae"]})
    return pd.DataFrame(rows)


def traffic_status(volume):
    if volume < 1500:
        return "🟢 Circulation fluide", "result-box-fluent"
    if volume < 3500:
        return "🟡 Circulation modérée", "result-box-moderate"
    if volume < 5500:
        return "🟠 Circulation dense", "result-box-dense"
    return "🔴 Embouteillage", "result-box-jam"


def style_plot(fig, height=380):
    fig.update_layout(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=45, b=10),
        xaxis=dict(gridcolor="#e2e8f0"), yaxis=dict(gridcolor="#e2e8f0"),
    )
    return fig


df = load_dataset()
weather_options = sorted(df["Weather"].unique().tolist())

st.markdown("""
<div class="academic-header">
    <h1>Projet Machine Learning S3 — Smart Traffic Prediction</h1>
    <p>Prédiction du volume horaire de trafic sur l'I-94 (Minneapolis) d'après l'heure, le jour et la météo — données réelles <em>UCI Machine Learning Repository</em>, modèle de régression linéaire développé <em>from scratch</em>.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Navigation")
    menu = st.radio("Sélectionnez une partie :", [
        "1. Test du modèle (Prédiction)",
        "2. Exploration des données (EDA)",
        "3. Entraînement & Algorithme From Scratch",
        "4. Évaluation & Validation Scikit-Learn",
        "5. Heures de pointe & Météo",
        "6. Validation croisée & Régularisation",
        "7. Illustrations mathématiques Manim",
    ])
    st.markdown("---")
    st.subheader("Paramètres de l'algorithme")
    lr = st.select_slider("Taux d'apprentissage (α) :",
                          options=[0.005, 0.01, 0.05, 0.1], value=0.05)
    n_iter = st.slider("Nombre d'itérations :", min_value=100, max_value=3000, value=1500, step=100)
    reg = st.select_slider("Régularisation L2 (Ridge λ) :", options=[0.0, 0.1, 1.0, 10.0, 50.0], value=0.0,
                           help="λ = 0 correspond à la régression linéaire standard.")
    st.markdown("---")
    st.caption(
        "**Projet ML - Semestre 3**  \n"
        "Implémentation : Python & NumPy  \n"
        "Données : UCI Metro Interstate Traffic Volume  \n"
        "Responsable : MAJOCH Yassmine (GLSID)  \n"
        "Équipe : KANBOUCH Ikram (GLSID), MONYBE Lina (CCN), CHATAR Imane (CCN)"
    )

(model, sk_model, scaler, encoder, feature_names,
 X_train, X_test, y_train, y_test) = get_trained_models(lr, n_iter, reg)


# ---------------------------------------------------------------- 1. PRÉDICTION
if menu == "1. Test du modèle (Prédiction)":
    st.subheader("1. Test de prédiction du volume de trafic")
    st.write(
        "Injectez une situation réelle (heure, jour, mois, météo, température, précipitations, "
        "nébulosité, jour férié) et obtenez le volume horaire estimé de véhicules : "
        r"$\hat{y} = X_{\text{scaled}} \cdot W + b$."
    )
    st.caption(
        "Les 88 variables sont construites avec un encodeur one-hot et un scaler "
        "ajustés **uniquement sur le jeu d'entraînement** (aucune fuite de données), "
        "puis réutilisés tels quels pour toute nouvelle prédiction."
    )

    st.markdown("**Charger un scénario de test rapide :**")
    c1, c2, c3 = st.columns(3)
    preset = None
    if c1.button("Exemple 1 : Mardi 8h, ciel dégagé"):
        preset = [8, 1, 10, "Clear", 22.0, 0.0, 0.0, 20.0, 0]
    if c2.button("Exemple 2 : Vendredi 17h, pluie"):
        preset = [17, 4, 6, "Rain", 12.0, 2.5, 0.0, 95.0, 0]
    if c3.button("Exemple 3 : Dimanche 3h, neige"):
        preset = [3, 6, 1, "Snow", -3.0, 0.0, 1.2, 90.0, 1]

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        v_hour = st.slider("Heure de la journée", 0, 23, int(preset[0]) if preset else 8)
        v_day = st.selectbox("Jour de la semaine", list(DAY_NAMES.keys()),
                             format_func=lambda d: DAY_NAMES[d],
                             index=int(preset[1]) if preset else 1)
        v_month = st.selectbox("Mois", list(range(1, 13)),
                               format_func=lambda m: f"{m:02d}",
                               index=int(preset[2]) - 1 if preset else 9)
        v_weather = st.selectbox("Condition météo (UCI)", weather_options,
                                 index=weather_options.index(preset[3]) if preset else 0)
    with col2:
        v_temp = st.slider("Température (°C)", -25.0, 42.0, float(preset[4]) if preset else 22.0, step=0.5)
        v_rain = st.slider("Pluie (mm/h)", 0.0, 20.0, float(preset[5]) if preset else 0.0, step=0.1)
        v_snow = st.slider("Neige (mm/h)", 0.0, 5.0, float(preset[6]) if preset else 0.0, step=0.1,
                           help="Snow_mm vaut 0 pour 99,87 % des observations (63 lignes non nulles "
                                "sur 48 204) : après standardisation son z-score atteint 612 à la "
                                "borne du curseur, ce qui rendait le poids appris non fiable. "
                                "La variable est donc exclue du modèle ; seul son caractère "
                                "« neige ou pas neige » est retenu, via l'indicateur IsSnowing.")
        v_clouds = st.slider("Nébulosité (%)", 0.0, 100.0, float(preset[7]) if preset else 20.0, step=1.0)
        v_holiday = st.selectbox("Jour férié ?", [0, 1],
                                 format_func=lambda x: "Non" if x == 0 else "Oui",
                                 index=int(preset[8]) if preset else 0)

    new_row = pd.DataFrame([{
        "Date": "2018-09-30", "Hour": v_hour, "DayOfWeek": v_day, "Month": v_month,
        "IsHoliday": v_holiday, "Temp_C": v_temp, "Rain_mm": v_rain,
        "Snow_mm": v_snow, "Clouds_pct": v_clouds, "Weather": v_weather,
        "TrafficVolume": 0.0,
    }])
    X_new, _, _ = build_feature_matrix(new_row, scaler=scaler, encoder=encoder)
    volume_raw = float(model.predict(X_new)[0])
    volume = float(np.clip(volume_raw, 0.0, 7280.0))
    status, box_class = traffic_status(volume)

    st.markdown("---")
    st.markdown("### Résultat du modèle")
    rc1, rc2 = st.columns([1.1, 1.3])
    with rc1:
        st.markdown(f"""
        <div class="{box_class}">
            <strong style="font-size:1.15rem;">Volume prédit : {volume:,.0f} véhicules/heure</strong><br>
            <strong>{status}</strong><br>
            Situation : {DAY_NAMES[v_day]} à {v_hour:02d}h, {v_weather.lower()}, {v_temp:.1f}°C.
        </div>
        """, unsafe_allow_html=True)
        st.progress(min(volume / 7280.0, 1.0))

        z_score = float(np.dot(X_new, model.W)[0, 0] + model.b)
        st.markdown(fr"""
        <div class="note-box">
            <strong>Détail du calcul matriciel :</strong><br>
            • Prétraitement : encodeur et scaler <strong>ajustés sur le jeu d'entraînement seul</strong>, puis appliqués à cette ligne<br>
            • Combinaison linéaire : $\hat{{y}} = X_{{scaled}} \cdot W + b = {z_score:,.1f}$ véhicules/heure<br>
            • Valeur bornée à $[0, 7280]$ (bornes physiques observées sur la cible) : <strong>{volume:,.0f}</strong> véhicules/heure<br>
            • Biais appris (b) : {model.b:,.1f}
        </div>
        <div class="note-box">
            <strong>Pourquoi borner&nbsp;?</strong> un modèle linéaire est non borné par construction :
            en dehors des domaines rencontrés à l'entraînement il peut produire une sortie négative ou
            supérieure à 7&nbsp;280, alors que le volume de trafic est physiquement compris entre
            0 et 7&nbsp;280 véhicules/heure. Le bornage est donc une contrainte physique, et non une
            correction du modèle.
        </div>
        """, unsafe_allow_html=True)

    with rc2:
        st.markdown("**Contribution des variables au volume prédit :**")
        contributions = X_new[0] * model.W.ravel()
        contrib_df = pd.DataFrame({
            "Variable": [feature_label(n) for n in feature_names],
            "Contribution": contributions,
            "Effet": ["Augmente le trafic" if c > 0 else "Réduit le trafic" for c in contributions],
        }).sort_values(by="Contribution", ascending=False).head(15)
        fig_bar = px.bar(contrib_df, x="Contribution", y="Variable", orientation="h",
                         color="Effet",
                         color_discrete_map={"Augmente le trafic": "#e11d48", "Réduit le trafic": "#16a34a"},
                         title="15 contributions dominantes (véhicules/heure)")
        fig_bar = style_plot(fig_bar, 420)
        fig_bar.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_bar, width="stretch")


# ---------------------------------------------------------------- 2. EDA
elif menu == "2. Exploration des données (EDA)":
    st.subheader("2. Exploration du jeu de données UCI (I-94, Minneapolis)")
    st.write(
        f"Le jeu de données contient **{len(df):,} observations horaires** enregistrées d'octobre 2012 "
        "à septembre 2018 sur l'autoroute Interstate 94. La cible `TrafficVolume` est le nombre de "
        "véhicules par heure (0 à 7 280)."
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="stat-box"><div class="stat-label">Observations</div><div class="stat-value">{len(df):,}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="stat-box"><div class="stat-label">Volume moyen</div><div class="stat-value">{df["TrafficVolume"].mean():,.0f}</div></div>', unsafe_allow_html=True)
    with k3:
        peak = int(df.groupby("Hour")["TrafficVolume"].mean().idxmax())
        st.markdown(f'<div class="stat-box"><div class="stat-label">Heure la plus chargée</div><div class="stat-value">{peak:02d}h</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="stat-box"><div class="stat-label">Jours fériés</div><div class="stat-value">{df["IsHoliday"].sum():,}</div></div>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["Aperçu", "Corrélations", "Statistiques"])
    with t1:
        st.dataframe(df.head(15), width="stretch")
        st.caption("Extrait de `dataset/traffic.csv` (source : UCI ML Repository).")
    with t2:
        corr = df.select_dtypes(include=[np.number]).corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, title="Corrélations de Pearson (variables numériques)")
        st.plotly_chart(style_plot(fig_corr, 520), width="stretch")
    with t3:
        st.dataframe(df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2),
                     width="stretch")


# ---------------------------------------------------------------- 3. ENTRAÎNEMENT
elif menu == "3. Entraînement & Algorithme From Scratch":
    st.subheader("3. Implémentation mathématique et descente de gradient")
    st.write("Régression linéaire multiple implémentée en Python/NumPy sans classes Scikit-Learn.")
    st.markdown(r"""
    #### Formules mathématiques :
    1. **Modèle :** $\hat{y} = X \cdot W + b$
    2. **Coût (MSE / 2) :** $J(W,b) = \frac{1}{2m}\sum_{i=1}^m(\hat{y}^{(i)}-y^{(i)})^2$
    3. **Gradients :** $\nabla_W J = \frac{1}{m}X^T(\hat{y}-y), \quad \nabla_b J = \frac{1}{m}\sum_i(\hat{y}^{(i)}-y^{(i)})$
    4. **Mise à jour :** $W := W - \alpha \nabla_W J, \quad b := b - \alpha \nabla_b J$
    5. **Régularisation Ridge (optionnelle) :** $J = \frac{1}{2m}\left[\sum(\hat y_i-y_i)^2 + \lambda\sum w_j^2\right]$
    """)
    st.caption(
        "Les variables dérivées `HourWeekend_XX` (interaction heure × week-end) et le mois en one-hot "
        "permettent au modèle de capturer des profils horaires très différents les jours ouvrés et le week-end."
    )
    st.markdown("#### Courbe de convergence :")
    loss_df = pd.DataFrame({"Itération": range(len(model.cost_history)), "Coût J": model.cost_history})
    fig_loss = px.line(loss_df, x="Itération", y="Coût J",
                       title=f"Évolution du coût (α = {lr}, {n_iter} itérations)")
    fig_loss.update_traces(line=dict(color="#0f2b5c", width=2.5))
    st.plotly_chart(style_plot(fig_loss), width="stretch")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("**Poids appris (top 15 par importance) :**")
        w_df = pd.DataFrame({"Variable": [feature_label(n) for n in feature_names],
                             "Poids W_j": model.W.ravel()})
        w_df["Abs"] = w_df["Poids W_j"].abs()
        st.dataframe(w_df.sort_values("Abs", ascending=False).head(15)[["Variable", "Poids W_j"]]
                     .style.format({"Poids W_j": "{:,.1f}"}), width="stretch")
    with c2:
        st.markdown(f"""
        <div class="note-box">
            • <strong>Coût initial :</strong> {model.cost_history[0]:,.0f}<br>
            • <strong>Coût final :</strong> {model.cost_history[-1]:,.0f}<br>
            • <strong>Biais (b) :</strong> {model.b:,.1f}<br>
            • <strong>Variables (après one-hot) :</strong> {len(feature_names)}
        </div>
        """, unsafe_allow_html=True)
        st.caption("Les variables étant standardisées, un poids de +100 signifie qu'un écart-type supplémentaire augmente le volume prédit de 100 véhicules/heure.")


# ---------------------------------------------------------------- 4. ÉVALUATION
elif menu == "4. Évaluation & Validation Scikit-Learn":
    st.subheader("4. Évaluation sur 20 % des données (9 640 observations)")
    st.write("Comparaison de notre implémentation avec `sklearn.linear_model.LinearRegression`.")
    y_pred = model.predict(X_test)
    metrics = regression_metrics_scratch(y_test, y_pred, n_features=X_test.shape[1])
    y_pred_sk = sk_model.predict(X_test)

    m1, m2, m3, m4 = st.columns(4)
    for col, label, value in [
        (m1, "R² (Test)", f"{metrics['r2']*100:.2f} %"),
        (m2, "RMSE", f"{metrics['rmse']:,.1f}"),
        (m3, "MAE", f"{metrics['mae']:,.1f}"),
        (m4, "R² ajusté", f"{metrics['adjusted_r2']*100:.2f} %"),
    ]:
        with col:
            st.markdown(f'<div class="stat-box"><div class="stat-label">{label}</div><div class="stat-value">{value}</div></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_pr = px.scatter(x=y_test, y=y_pred, opacity=0.25,
                            labels={"x": "Volume réel", "y": "Volume prédit"},
                            title=f"Prédits vs Réels (R² = {metrics['r2']:.3f})")
        fig_pr.add_shape(type="line", line=dict(dash="dash", color="#e11d48", width=2),
                         x0=0, y0=0, x1=7280, y1=7280)
        st.plotly_chart(style_plot(fig_pr), width="stretch")
    with c2:
        fig_res = px.scatter(x=y_pred, y=y_test - y_pred, opacity=0.25,
                             labels={"x": "Volume prédit", "y": "Résidu"},
                             title="Distribution des résidus")
        fig_res.add_hline(y=0, line_dash="dash", line_color="#e11d48", line_width=2)
        st.plotly_chart(style_plot(fig_res), width="stretch")

    st.markdown("#### Comparatif From Scratch vs Scikit-Learn")
    st.table(pd.DataFrame({
        "Métrique": ["MSE", "RMSE", "MAE", "R²"],
        "Notre modèle From Scratch": [f"{metrics['mse']:,.1f}", f"{metrics['rmse']:,.1f}",
                                      f"{metrics['mae']:,.1f}", f"{metrics['r2']:.4f}"],
        "Scikit-Learn": [f"{mean_squared_error(y_test, y_pred_sk):,.1f}",
                         f"{np.sqrt(mean_squared_error(y_test, y_pred_sk)):,.1f}",
                         f"{mean_absolute_error(y_test, y_pred_sk):,.1f}",
                         f"{r2_score(y_test, y_pred_sk):.4f}"],
    }))


# ---------------------------------------------------------------- 5. POINTES & MÉTÉO
elif menu == "5. Heures de pointe & Météo":
    st.subheader("5. Heures de pointe et impact météorologique (données réelles)")
    pivot = df.pivot_table(index="Hour", columns="DayOfWeek", values="TrafficVolume", aggfunc="mean")
    pivot.columns = [DAY_NAMES[int(c)] for c in pivot.columns]
    fig_heat = px.imshow(pivot.T, color_continuous_scale="YlOrRd", aspect="auto",
                         labels={"x": "Heure", "y": "Jour", "color": "Volume moyen"},
                         title="Volume moyen par jour et par heure")
    st.plotly_chart(style_plot(fig_heat, 430), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        wm = df.groupby("Weather")["TrafficVolume"].mean().sort_values()
        fig_w = px.bar(x=wm.values, y=wm.index, orientation="h",
                       labels={"x": "Volume moyen", "y": "Météo"},
                       title="Impact de la météo")
        fig_w.update_traces(marker_color="#2563eb")
        st.plotly_chart(style_plot(fig_w, 370), width="stretch")
    with c2:
        dm = df.groupby("DayOfWeek")["TrafficVolume"].mean()
        fig_d = px.bar(x=[DAY_NAMES[int(d)] for d in dm.index], y=dm.values,
                       labels={"x": "Jour", "y": "Volume moyen"},
                       title="Volume moyen par jour")
        fig_d.update_traces(marker_color="#0f2b5c")
        st.plotly_chart(style_plot(fig_d, 370), width="stretch")

    st.markdown("""
    <div class="note-box"><strong>Intérêt villes intelligentes :</strong> ces profils horaires réels
    alimentent la signalisation dynamique, l'information voyageurs et les politiques de transport durable.</div>
    """, unsafe_allow_html=True)


# --------------------------------------------------- 6. VALIDATION CROISÉE / RIDGE
elif menu == "6. Validation croisée & Régularisation":
    st.subheader("6. Validation croisée 5-fold et régularisation Ridge")
    st.write(
        "Pour vérifier que la performance n'est pas un artefact d'un seul découpage train/test, "
        "nous évaluons le modèle sur 5 plis différents (validation croisée implémentée from scratch)."
    )
    cv = get_cv_results(lr, n_iter, reg)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="stat-label">R² moyen (5-fold)</div><div class="stat-value">{cv["mean_r2"]*100:.2f} %</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><div class="stat-label">Écart-type R²</div><div class="stat-value">± {cv["std_r2"]*100:.2f} %</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-box"><div class="stat-label">RMSE moyenne</div><div class="stat-value">{cv["mean_rmse"]:.1f}</div></div>', unsafe_allow_html=True)

    folds_df = pd.DataFrame(cv["folds"])
    fig_cv = px.bar(folds_df, x="fold", y="r2", labels={"fold": "Pli", "r2": "R²"},
                    title="R² sur chacun des 5 plis")
    fig_cv.add_hline(y=cv["mean_r2"], line_dash="dash", line_color="#e11d48",
                     annotation_text="R² moyen")
    fig_cv = style_plot(fig_cv, 370)
    st.plotly_chart(fig_cv, width="stretch")
    st.dataframe(folds_df.style.format({"r2": "{:.4f}", "rmse": "{:.1f}", "mae": "{:.1f}"}),
                 width="stretch")

    st.markdown("#### Comparaison des valeurs de λ (Ridge)")
    st.write("Sur ces données, l'ajout d'une pénalité L2 n'améliore pas la généralisation : le modèle n'est pas en surapprentissage.")
    st.dataframe(get_ridge_comparison(lr, n_iter).style.format(
        {"R²": "{:.2f} %", "RMSE": "{:.1f}", "MAE": "{:.1f}"}), width="stretch")

    st.markdown(f"""
    <div class="note-box"><strong>Conclusion :</strong> le R² moyen en validation croisée est de
    {cv['mean_r2']*100:.2f} % ± {cv['std_r2']*100:.2f} %, très proche du R² sur le jeu de test.
    Le meilleur compromis est donc λ = 0 (régression linéaire standard) avec
    {len(feature_names)} variables explicatives dont {len(INTERACTION_FEATURES)} interactions heure × week-end.</div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------- 7. MANIM
elif menu == "7. Illustrations mathématiques Manim":
    st.subheader("7. Illustration mathématique réalisée avec Manim")
    st.write("Vidéo illustrant la droite de régression, le coût MSE et la descente de gradient.")

    vid_path = os.path.join(BASE_DIR, "manim", "VideoMathematiqueComplete.mp4")
    if not os.path.exists(vid_path):
        vid_path = os.path.join(BASE_DIR, "media", "videos", "scenes_math_regression_lineaire",
                                "720p30", "VideoMathematiqueComplete.mp4")
    if os.path.exists(vid_path):
        st.video(vid_path)
        st.caption("Fichier : `manim/VideoMathematiqueComplete.mp4` (720p, 30 fps).")
    else:
        st.info("Vidéo non trouvée. Lancez : `manim -qm manim/scenes_math_regression_lineaire.py VideoMathematiqueComplete`")

    st.markdown(r"""
    #### Contenu pédagogique :
    1. **Droite de régression :** ajustement progressif de $\hat{y} = wx + b$.
    2. **Coût MSE :** $J(w) = \frac{1}{2m}\sum(\hat{y}_i-y_i)^2$, parabole convexe.
    3. **Descente de gradient :** le gradient guide le pas vers le minimum.
    4. **Forme vectorisée :** $\nabla_W J = \frac{1}{m}X^T(\hat{y}-y)$.
    """)
