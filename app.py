"""
ÉTAPE 6 — Interface Streamlit
Dashboard interactif — Prédiction Consommation Électrique
Auteur : Aminata Diallo
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib

# ─────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Prédiction Conso Électrique",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background-color: #0d1117; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; color: #e6edf3; }
.kpi {
    background: linear-gradient(135deg, #161b22, #1c2128);
    border: 1px solid #30363d; border-radius: 8px;
    padding: 16px 20px; text-align: center;
}
.kpi-label { color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1px; }
.kpi-value { color: #58a6ff; font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; font-weight: 600; }
.kpi-sub   { color: #3fb950; font-size: 0.78rem; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)

FEATURE_COLS = [
    "hour", "dayofweek", "month", "year", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "dow_sin", "dow_cos", "woy_sin", "woy_cos",
    "temperature_c", "temp_below_15", "temp_squared", "temp_cat",
    "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_48h", "lag_168h",
    "rolling_mean_6h", "rolling_mean_24h", "rolling_mean_168h",
    "rolling_std_24h", "rolling_max_24h", "rolling_min_24h",
]

METRICS = {
    "XGBoost"      : {"MAE": 0.898, "RMSE": 1.310, "R²": 0.9876, "MAPE": 2.44},
    "Random Forest": {"MAE": 1.058, "RMSE": 1.563, "R²": 0.9824, "MAPE": 2.85},
    "Ridge"        : {"MAE": 1.550, "RMSE": 2.021, "R²": 0.9705, "MAPE": 4.47},
}

# ─────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_features():
    df = pd.read_csv("data_features.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)

@st.cache_resource(show_spinner=False)
def load_models():
    return {
        "XGBoost"      : joblib.load("models/xgboost.pkl"),
        "Random Forest": joblib.load("models/random_forest.pkl"),
        "Ridge"        : joblib.load("models/ridge.pkl"),
    }

@st.cache_data(show_spinner=False)
def load_forecast():
    df = pd.read_csv("prevision_72h.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df

with st.spinner("⚡ Chargement…"):
    df       = load_features()
    models   = load_models()
    forecast = load_forecast()

split_idx  = int(len(df) * 0.80)
df_test    = df.iloc[split_idx:]
X_test     = df_test[FEATURE_COLS]
y_test     = df_test["consommation_gw"]
y_pred_xgb = models["XGBoost"].predict(X_test)
y_pred_rf  = models["Random Forest"].predict(X_test)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Paramètres")
    model_choice = st.selectbox("Modèle", ["XGBoost", "Random Forest", "Comparaison"])
    n_display    = st.slider("Heures affichées (test)", 100, 1000, 336, 24)
    st.markdown("---")
    st.markdown("### 📋 Métriques (test)")
    st.dataframe(pd.DataFrame(METRICS).T, use_container_width=True)
    st.markdown("---")
    st.markdown("""
    **Aminata Diallo**  
    M1 Cybersécurité & Science des Données  
    Université Paris 8  
    `XGBoost · Scikit-learn · Streamlit`
    """)

# ─────────────────────────────────────────────
# HEADER + KPI
# ─────────────────────────────────────────────

st.markdown("""
<h1 style="color:#58a6ff; margin-bottom:2px;">⚡ Prédiction Consommation Électrique</h1>
<p style="color:#8b949e; font-family:'IBM Plex Mono',monospace; font-size:0.82rem;">
France · 2020–2024 · XGBoost + Random Forest · Données RTE-like
</p>
<hr style="border-color:#30363d; margin:10px 0 20px 0;">
""", unsafe_allow_html=True)

for col, (label, value, sub) in zip(st.columns(4), [
    ("XGBoost · MAE",  "0.898 GW", "↓ erreur absolue moyenne"),
    ("XGBoost · R²",   "0.9876",   "↑ variance expliquée"),
    ("XGBoost · MAPE", "2.44 %",   "↓ erreur relative"),
    ("Données",        "43 657",   "observations horaires"),
]):
    with col:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ONGLETS
# ─────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Prédictions vs Réel",
    "🔮 Prévision 72h",
    "🏆 Importance features",
    "📊 Analyse EDA"
])

# ── TAB 1 ─────────────────────────────────────
with tab1:
    st.markdown("### Prédictions vs Valeurs réelles (jeu de test)")
    idx    = df_test.index[-n_display:]
    y_real = y_test.loc[idx]
    xgb_s  = pd.Series(y_pred_xgb[-n_display:], index=idx)
    rf_s   = pd.Series(y_pred_rf[-n_display:],  index=idx)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_test.loc[idx, "timestamp"], y=y_real.values,
                             name="Réel", line=dict(color="#58a6ff", width=1.5)))
    if model_choice in ["XGBoost", "Comparaison"]:
        fig.add_trace(go.Scatter(x=df_test.loc[idx, "timestamp"], y=xgb_s.values,
                                 name="XGBoost", line=dict(color="#f78166", width=1.5, dash="dot")))
    if model_choice in ["Random Forest", "Comparaison"]:
        fig.add_trace(go.Scatter(x=df_test.loc[idx, "timestamp"], y=rf_s.values,
                                 name="Random Forest", line=dict(color="#3fb950", width=1.5, dash="dash")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                      height=380, margin=dict(l=20, r=20, t=20, b=20),
                      yaxis_title="Consommation (GW)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02),
                      xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
    st.plotly_chart(fig, use_container_width=True)

    errors = y_real.values - y_pred_xgb[-n_display:]
    col1, col2 = st.columns(2)
    with col1:
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=errors, nbinsx=50, marker_color="#58a6ff", opacity=0.85))
        fig2.add_vline(x=0, line_color="#f78166", line_dash="dash", line_width=2)
        fig2.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                           height=280, title="Distribution des résidus",
                           xaxis_title="Erreur (GW)", yaxis_title="Fréquence",
                           margin=dict(l=10, r=10, t=40, b=10),
                           xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=y_real.values, y=y_pred_xgb[-n_display:],
                                  mode="markers", marker=dict(color="#58a6ff", size=3, opacity=0.4)))
        mn, mx = y_real.min(), y_real.max()
        fig3.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx],
                                  line=dict(color="#f78166", dash="dash"), name="Parfait"))
        fig3.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                           height=280, title="Réel vs Prédit",
                           xaxis_title="Réel (GW)", yaxis_title="Prédit (GW)",
                           margin=dict(l=10, r=10, t=40, b=10),
                           xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
        st.plotly_chart(fig3, use_container_width=True)

# ── TAB 2 ─────────────────────────────────────
with tab2:
    st.markdown("### Prévision 72 heures — XGBoost")
    context = df.tail(168)
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=context["timestamp"], y=context["consommation_gw"],
                              name="Historique (J-7)", line=dict(color="#8b949e", width=1.2)))
    fig4.add_trace(go.Scatter(x=forecast["timestamp"], y=forecast["predicted_gw"],
                              name="Prévision 72h", line=dict(color="#f78166", width=2)))
    fig4.add_trace(go.Scatter(
        x=list(forecast["timestamp"]) + list(forecast["timestamp"][::-1]),
        y=list(forecast["ci_upper"]) + list(forecast["ci_lower"][::-1]),
        fill="toself", fillcolor="rgba(247,129,102,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="Intervalle de confiance"))
    fig4.add_vline(x=str(df["timestamp"].iloc[-1]),
                   line_color="#58a6ff", line_dash="dash", line_width=1.5)
    fig4.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                       height=400, margin=dict(l=20, r=20, t=20, b=20),
                       yaxis_title="Consommation (GW)",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02),
                       xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
    st.plotly_chart(fig4, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Statistiques**")
        for k, v in {
            "Min prédit": f"{forecast['predicted_gw'].min():.1f} GW",
            "Max prédit": f"{forecast['predicted_gw'].max():.1f} GW",
            "Moyenne"   : f"{forecast['predicted_gw'].mean():.1f} GW",
            "Temp. moy.": f"{forecast['temperature_c'].mean():.1f} °C",
        }.items():
            st.markdown(f"- **{k}** : {v}")
    with col2:
        st.dataframe(
            forecast[["timestamp", "predicted_gw", "ci_lower", "ci_upper"]].head(12),
            use_container_width=True, hide_index=True)

# ── TAB 3 ─────────────────────────────────────
with tab3:
    st.markdown("### Importance des features — XGBoost")
    fi = pd.DataFrame({"feature": FEATURE_COLS,
                        "importance": models["XGBoost"].feature_importances_}
                      ).sort_values("importance", ascending=False)
    fig5 = px.bar(fi.head(20), x="importance", y="feature", orientation="h",
                  color="importance", color_continuous_scale=["#1c2128", "#58a6ff"],
                  template="plotly_dark")
    fig5.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", height=500,
                       margin=dict(l=10, r=10, t=20, b=10),
                       yaxis=dict(autorange="reversed", gridcolor="#21262d"),
                       xaxis=dict(gridcolor="#21262d"), coloraxis_showscale=False)
    st.plotly_chart(fig5, use_container_width=True)

    st.markdown("**Explication des top features :**")
    for feat, expl in {
        "lag_1h / lag_24h / lag_168h": "Mémoire temporelle — la conso passée est le meilleur prédicteur",
        "rolling_mean_24h"           : "Tendance récente sur 24h",
        "temp_below_15"              : "Thermosensibilité — chauffage électrique sous 15°C",
        "hour_sin / hour_cos"        : "Profil horaire (pointes matin/soir)",
        "month_sin / month_cos"      : "Saisonnalité hiver/été",
    }.items():
        st.markdown(f"- **{feat}** : {expl}")

# ── TAB 4 ─────────────────────────────────────
with tab4:
    st.markdown("### Analyse exploratoire des données")
    col1, col2 = st.columns(2)
    with col1:
        hourly = df.groupby("hour")["consommation_gw"].mean()
        fig6 = go.Figure()
        fig6.add_trace(go.Scatter(x=hourly.index, y=hourly.values,
                                  fill="tozeroy", fillcolor="rgba(88,166,255,0.15)",
                                  line=dict(color="#58a6ff", width=2)))
        fig6.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                           height=280, title="Profil horaire moyen",
                           xaxis_title="Heure", yaxis_title="GW",
                           margin=dict(l=10, r=10, t=40, b=10),
                           xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
        st.plotly_chart(fig6, use_container_width=True)
    with col2:
        monthly = df.groupby("month")["consommation_gw"].mean()
        mois = ["Jan","Fév","Mar","Avr","Mai","Jun","Jul","Aoû","Sep","Oct","Nov","Déc"]
        fig7 = go.Figure()
        fig7.add_trace(go.Bar(x=mois, y=monthly.values, opacity=0.85,
                              marker_color=["#9467bd"]*3+["#1f77b4"]*3+["#2ca02c"]*3+["#ff7f0e"]*3))
        fig7.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                           height=280, title="Consommation moyenne par mois", yaxis_title="GW",
                           margin=dict(l=10, r=10, t=40, b=10),
                           xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
        st.plotly_chart(fig7, use_container_width=True)

    sample = df.sample(3000, random_state=42)
    fig8 = go.Figure()
    fig8.add_trace(go.Scatter(x=sample["temperature_c"], y=sample["consommation_gw"],
                              mode="markers",
                              marker=dict(color=sample["hour"], colorscale="Plasma",
                                          size=4, opacity=0.4,
                                          colorbar=dict(title="Heure"))))
    fig8.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                       height=320, title="Température vs Consommation (coloré par heure)",
                       xaxis_title="Température (°C)", yaxis_title="Consommation (GW)",
                       margin=dict(l=10, r=10, t=40, b=10),
                       xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"))
    st.plotly_chart(fig8, use_container_width=True)
