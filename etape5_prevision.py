"""
ÉTAPE 5 — Prévision 72 heures
Utilise le modèle XGBoost entraîné à l'étape 4
pour prédire les 72 prochaines heures heure par heure.
Auteur : Aminata Diallo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import joblib
import os
from datetime import timedelta

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

FEATURES_FILE = "data_features.csv"
MODEL_FILE    = "models/xgboost.pkl"
OUTPUT_DIR    = "eda_outputs"
FORECAST_FILE = "prevision_72h.csv"
HORIZON       = 72   # heures à prédire
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "hour", "dayofweek", "month", "year", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "dow_sin", "dow_cos", "woy_sin", "woy_cos",
    "temperature_c", "temp_below_15", "temp_squared", "temp_cat",
    "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_48h", "lag_168h",
    "rolling_mean_6h", "rolling_mean_24h", "rolling_mean_168h",
    "rolling_std_24h", "rolling_max_24h", "rolling_min_24h",
]


# ─────────────────────────────────────────────
# 0. CHARGEMENT
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


# ─────────────────────────────────────────────
# 1. GÉNÉRATION DES FEATURES FUTURES
# ─────────────────────────────────────────────

def build_future_row(future_ts, history: list, temp: float, holidays: list) -> dict:
    """
    Construit une ligne de features pour une heure future.
    Les lags sont calculés à partir de l'historique connu + prédictions précédentes.
    """
    h   = future_ts.hour
    dow = future_ts.weekday()
    m   = future_ts.month
    y   = future_ts.year
    doy = future_ts.timetuple().tm_yday
    woy = future_ts.isocalendar()[1]

    date_str   = future_ts.strftime("%Y-%m-%d")
    is_weekend = int(dow >= 5)
    is_holiday = int(date_str in holidays)

    row = {
        "hour"       : h,
        "dayofweek"  : dow,
        "month"      : m,
        "year"       : y,
        "is_weekend" : is_weekend,
        "is_holiday" : is_holiday,
        "hour_sin"   : np.sin(2 * np.pi * h / 24),
        "hour_cos"   : np.cos(2 * np.pi * h / 24),
        "month_sin"  : np.sin(2 * np.pi * m / 12),
        "month_cos"  : np.cos(2 * np.pi * m / 12),
        "dow_sin"    : np.sin(2 * np.pi * dow / 7),
        "dow_cos"    : np.cos(2 * np.pi * dow / 7),
        "woy_sin"    : np.sin(2 * np.pi * woy / 52),
        "woy_cos"    : np.cos(2 * np.pi * woy / 52),
        "temperature_c"  : temp,
        "temp_below_15"  : max(0, 15 - temp),
        "temp_squared"   : temp ** 2,
        "temp_cat"       : int(pd.cut([temp],
                               bins=[-20, 0, 5, 10, 15, 20, 25, 40],
                               labels=[0, 1, 2, 3, 4, 5, 6])[0]),
        # Lags — on pioche dans l'historique
        "lag_1h"   : history[-1]   if len(history) >= 1   else np.nan,
        "lag_2h"   : history[-2]   if len(history) >= 2   else np.nan,
        "lag_3h"   : history[-3]   if len(history) >= 3   else np.nan,
        "lag_24h"  : history[-24]  if len(history) >= 24  else np.nan,
        "lag_48h"  : history[-48]  if len(history) >= 48  else np.nan,
        "lag_168h" : history[-168] if len(history) >= 168 else np.nan,
        # Moyennes mobiles
        "rolling_mean_6h"   : np.mean(history[-6:])   if len(history) >= 6   else np.mean(history),
        "rolling_mean_24h"  : np.mean(history[-24:])  if len(history) >= 24  else np.mean(history),
        "rolling_mean_168h" : np.mean(history[-168:]) if len(history) >= 168 else np.mean(history),
        "rolling_std_24h"   : np.std(history[-24:])   if len(history) >= 24  else np.std(history),
        "rolling_max_24h"   : np.max(history[-24:])   if len(history) >= 24  else np.max(history),
        "rolling_min_24h"   : np.min(history[-24:])   if len(history) >= 24  else np.min(history),
    }
    return row


# ─────────────────────────────────────────────
# 2. PRÉVISION HEURE PAR HEURE
# ─────────────────────────────────────────────

def forecast_72h(model, df: pd.DataFrame, horizon: int = 72):
    """
    Prévision récursive : à chaque heure, on prédit t+1
    puis on l'ajoute à l'historique pour prédire t+2, etc.
    """
    # Historique des 168 dernières heures connues (S-1)
    history = list(df["consommation_gw"].values[-168:])

    # Températures futures synthétiques (même saison)
    last_ts  = df["timestamp"].iloc[-1].to_pydatetime()
    np.random.seed(0)
    last_doy = last_ts.timetuple().tm_yday
    future_temps = [
        round(-12 * np.cos(2 * np.pi * ((last_doy + i // 24) % 365 - 15) / 365)
              + 12 + np.random.normal(0, 1.5), 1)
        for i in range(1, horizon + 1)
    ]

    # Jours fériés
    holidays = []
    for y in range(2020, 2026):
        holidays += [f"{y}-01-01", f"{y}-05-01", f"{y}-05-08",
                     f"{y}-07-14", f"{y}-08-15", f"{y}-11-01",
                     f"{y}-11-11", f"{y}-12-25"]

    forecasts  = []
    timestamps = []

    for i in range(horizon):
        future_ts = last_ts + timedelta(hours=i + 1)
        temp      = future_temps[i]

        row    = build_future_row(future_ts, history, temp, holidays)
        X_row  = pd.DataFrame([row])[FEATURE_COLS]
        pred   = float(model.predict(X_row)[0])
        pred   = round(np.clip(pred, 25, 90), 3)

        forecasts.append(pred)
        timestamps.append(future_ts)
        history.append(pred)   # la prédiction devient un lag pour la suivante

    df_forecast = pd.DataFrame({
        "timestamp"      : timestamps,
        "predicted_gw"   : forecasts,
        "temperature_c"  : future_temps,
    })
    return df_forecast


# ─────────────────────────────────────────────
# 3. INTERVALLE DE CONFIANCE (bootstrap simple)
# ─────────────────────────────────────────────

def add_confidence_interval(df_forecast: pd.DataFrame, rmse: float) -> pd.DataFrame:
    """
    Intervalle de confiance basé sur le RMSE du modèle.
    L'incertitude grandit avec l'horizon (erreur cumulée).
    """
    horizons = np.arange(1, len(df_forecast) + 1)
    # Incertitude croissante : RMSE * sqrt(horizon)
    uncertainty = rmse * np.sqrt(horizons / 24)

    df_forecast["ci_lower"] = np.round(df_forecast["predicted_gw"] - uncertainty, 3)
    df_forecast["ci_upper"] = np.round(df_forecast["predicted_gw"] + uncertainty, 3)
    df_forecast["ci_lower"] = df_forecast["ci_lower"].clip(25, 90)
    df_forecast["ci_upper"] = df_forecast["ci_upper"].clip(25, 90)
    return df_forecast


# ─────────────────────────────────────────────
# 4. VISUALISATION
# ─────────────────────────────────────────────

def plot_forecast(df: pd.DataFrame, df_forecast: pd.DataFrame, rmse: float):
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle("Prévision de consommation électrique — 72 heures", fontsize=13, fontweight="bold")

    # ── Vue contexte : J-7 + prévision 72h
    context = df.tail(168)   # 7 jours d'historique
    axes[0].plot(context["timestamp"], context["consommation_gw"],
                 color="#1f77b4", linewidth=1.5, label="Historique (J-7)")
    axes[0].plot(df_forecast["timestamp"], df_forecast["predicted_gw"],
                 color="#d62728", linewidth=2, label="Prévision 72h")
    axes[0].fill_between(
        df_forecast["timestamp"],
        df_forecast["ci_lower"],
        df_forecast["ci_upper"],
        color="#d62728", alpha=0.15, label=f"Intervalle de confiance (±RMSE·√h)"
    )
    axes[0].axvline(df["timestamp"].iloc[-1], color="gray",
                    linestyle="--", linewidth=1, alpha=0.7, label="Maintenant")
    axes[0].set_title("Contexte J-7 + Prévision 72h")
    axes[0].set_ylabel("Consommation (GW)")
    axes[0].legend(loc="upper left")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(True, alpha=0.3)

    # ── Détail prévision 72h avec température
    ax2  = axes[1]
    ax2b = ax2.twinx()

    ax2.plot(df_forecast["timestamp"], df_forecast["predicted_gw"],
             color="#d62728", linewidth=2, label="Prévision (GW)")
    ax2.fill_between(df_forecast["timestamp"],
                     df_forecast["ci_lower"], df_forecast["ci_upper"],
                     color="#d62728", alpha=0.15)
    ax2b.plot(df_forecast["timestamp"], df_forecast["temperature_c"],
              color="#2ca02c", linewidth=1.2, linestyle="--", alpha=0.7, label="Température (°C)")

    ax2.set_title("Détail prévision 72h + température prévue")
    ax2.set_ylabel("Consommation (GW)", color="#d62728")
    ax2b.set_ylabel("Température (°C)", color="#2ca02c")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(True, alpha=0.3)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/10_prevision_72h.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 50)
    print("  ÉTAPE 5 — Prévision 72 heures")
    print("=" * 50)

    print(f"\n[1/5] Chargement des données et du modèle...")
    df    = load_data(FEATURES_FILE)
    model = joblib.load(MODEL_FILE)
    print(f"      ✅ Modèle XGBoost chargé")
    print(f"      ✅ Dernière observation : {df['timestamp'].iloc[-1]}")

    print(f"\n[2/5] Prévision récursive sur {HORIZON} heures...")
    df_forecast = forecast_72h(model, df, HORIZON)
    print(f"      ✅ {len(df_forecast)} heures prédites")
    print(f"      De : {df_forecast['timestamp'].iloc[0]}")
    print(f"      À  : {df_forecast['timestamp'].iloc[-1]}")

    print(f"\n[3/5] Calcul de l'intervalle de confiance...")
    RMSE = 1.31   # RMSE XGBoost obtenu à l'étape 4
    df_forecast = add_confidence_interval(df_forecast, RMSE)
    print(f"      ✅ RMSE de base : {RMSE} GW")

    print(f"\n[4/5] Visualisation...")
    plot_forecast(df, df_forecast, RMSE)

    print(f"\n[5/5] Sauvegarde → {FORECAST_FILE}")
    df_forecast.to_csv(FORECAST_FILE, index=False)
    print(f"      ✅ Fichier sauvegardé")

    print(f"\n── Aperçu des 6 premières heures ────────────")
    print(df_forecast[["timestamp", "predicted_gw", "ci_lower", "ci_upper"]].head(6).to_string(index=False))

    print(f"\n── Statistiques de la prévision ─────────────")
    print(f"  Min prédit : {df_forecast['predicted_gw'].min():.1f} GW")
    print(f"  Max prédit : {df_forecast['predicted_gw'].max():.1f} GW")
    print(f"  Moyenne    : {df_forecast['predicted_gw'].mean():.1f} GW")

    print("\n✅ Étape 5 terminée. Lance etape6_streamlit.py ensuite.")
