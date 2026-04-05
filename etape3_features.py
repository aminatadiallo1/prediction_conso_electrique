"""
ÉTAPE 3 — Feature Engineering
Consommation électrique française horaire 2020-2024
Auteur : Aminata Diallo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

INPUT_FILE  = "data_rte_brute.csv"
OUTPUT_FILE = "data_features.csv"
OUTPUT_DIR  = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 0. CHARGEMENT
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 1. FEATURES CALENDAIRES CYCLIQUES
# ─────────────────────────────────────────────

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodage sin/cos pour capturer la périodicité.
    Exemple : heure 23 et heure 0 sont proches → sin/cos le capte,
    un entier brut (23 vs 0) ne le capte pas.
    """
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["dow_sin"]   = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["dayofweek"] / 7)

    # Numéro de semaine
    df["weekofyear"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["woy_sin"]    = np.sin(2 * np.pi * df["weekofyear"] / 52)
    df["woy_cos"]    = np.cos(2 * np.pi * df["weekofyear"] / 52)

    return df


# ─────────────────────────────────────────────
# 2. FEATURES MÉTÉO
# ─────────────────────────────────────────────

def add_meteo_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Thermosensibilité : en France, chaque degré sous 15°C
    entraîne ~1,2 GW de consommation supplémentaire (chauffage électrique).
    """
    # Effet non-linéaire du froid
    df["temp_below_15"] = np.maximum(0, 15 - df["temperature_c"])
    df["temp_squared"]  = df["temperature_c"] ** 2

    # Catégorie de température (utile pour le modèle)
    df["temp_cat"] = pd.cut(
        df["temperature_c"],
        bins=[-20, 0, 5, 10, 15, 20, 25, 40],
        labels=[0, 1, 2, 3, 4, 5, 6]
    ).astype(int)

    return df


# ─────────────────────────────────────────────
# 3. FEATURES TEMPORELLES (LAGS)
# ─────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Les lags donnent au modèle la mémoire du passé.
    Sans lags, le modèle ignore ce qui s'est passé avant.

    Lags choisis :
      - 1h, 2h, 3h    : tendance immédiate
      - 24h           : même heure hier (J-1)
      - 48h           : même heure avant-hier (J-2)
      - 168h          : même heure la semaine dernière (S-1)
    """
    for lag in [1, 2, 3, 24, 48, 168]:
        df[f"lag_{lag}h"] = df["consommation_gw"].shift(lag)

    return df


# ─────────────────────────────────────────────
# 4. FEATURES MOYENNES MOBILES
# ─────────────────────────────────────────────

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Les moyennes mobiles capturent les tendances récentes.
    On utilise shift(1) pour éviter le data leakage
    (ne pas utiliser la valeur actuelle pour la prédire).
    """
    base = df["consommation_gw"].shift(1)

    df["rolling_mean_6h"]   = base.rolling(6).mean()
    df["rolling_mean_24h"]  = base.rolling(24).mean()
    df["rolling_mean_168h"] = base.rolling(168).mean()
    df["rolling_std_24h"]   = base.rolling(24).std()
    df["rolling_max_24h"]   = base.rolling(24).max()
    df["rolling_min_24h"]   = base.rolling(24).min()

    return df


# ─────────────────────────────────────────────
# 5. NETTOYAGE FINAL
# ─────────────────────────────────────────────

def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Supprime les NaN introduits par les lags (les 168 premières lignes).
    Vérifie qu'il ne reste aucune valeur manquante.
    """
    n_avant = len(df)
    df = df.dropna().reset_index(drop=True)
    n_apres = len(df)
    print(f"  Lignes supprimées (lags) : {n_avant - n_apres}")
    print(f"  Lignes conservées        : {n_apres:,}")
    print(f"  Valeurs nulles restantes : {df.isnull().sum().sum()}")
    return df


# ─────────────────────────────────────────────
# 6. VISUALISATION DES FEATURES CLÉS
# ─────────────────────────────────────────────

def plot_features(df: pd.DataFrame):
    """Visualise l'encodage cyclique et les lags."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Feature Engineering — Visualisation", fontsize=13, fontweight="bold")

    # ── Encodage cyclique heure
    hours = np.arange(24)
    axes[0, 0].plot(hours, np.sin(2 * np.pi * hours / 24),
                    label="hour_sin", color="#1f77b4", linewidth=2)
    axes[0, 0].plot(hours, np.cos(2 * np.pi * hours / 24),
                    label="hour_cos", color="#ff7f0e", linewidth=2)
    axes[0, 0].set_title("Encodage cyclique — Heure")
    axes[0, 0].set_xlabel("Heure")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # ── Thermosensibilité
    temps = np.linspace(-10, 30, 100)
    axes[0, 1].plot(temps, np.maximum(0, 15 - temps),
                    color="#d62728", linewidth=2)
    axes[0, 1].axvline(15, color="gray", linestyle="--", alpha=0.6, label="Seuil 15°C")
    axes[0, 1].set_title("Feature thermosensibilité : max(0, 15 − T°)")
    axes[0, 1].set_xlabel("Température (°C)")
    axes[0, 1].set_ylabel("Surplus de charge (GW)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # ── Corrélation lags vs cible (sur échantillon)
    lags   = ["lag_1h", "lag_24h", "lag_48h", "lag_168h"]
    corrs  = [df["consommation_gw"].corr(df[l]) for l in lags]
    colors = ["#2ca02c" if c > 0.9 else "#ff7f0e" if c > 0.8 else "#d62728" for c in corrs]
    axes[1, 0].bar(lags, corrs, color=colors)
    axes[1, 0].set_title("Corrélation lags → consommation")
    axes[1, 0].set_ylabel("Corrélation de Pearson")
    axes[1, 0].set_ylim(0, 1)
    for i, v in enumerate(corrs):
        axes[1, 0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    # ── Moyenne mobile 24h vs conso réelle (zoom 2 semaines)
    zoom = df.iloc[1000:1336]
    axes[1, 1].plot(zoom.index, zoom["consommation_gw"],
                    color="#1f77b4", linewidth=1, alpha=0.7, label="Réel")
    axes[1, 1].plot(zoom.index, zoom["rolling_mean_24h"],
                    color="#d62728", linewidth=2, label="Moyenne mobile 24h")
    axes[1, 1].set_title("Moyenne mobile 24h vs consommation réelle")
    axes[1, 1].set_ylabel("Consommation (GW)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/06_features.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────

FEATURE_COLS = [
    # Calendaire brut
    "hour", "dayofweek", "month", "year", "is_weekend", "is_holiday",
    # Calendaire cyclique
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "dow_sin", "dow_cos", "woy_sin", "woy_cos",
    # Météo
    "temperature_c", "temp_below_15", "temp_squared", "temp_cat",
    # Lags
    "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_48h", "lag_168h",
    # Moyennes mobiles
    "rolling_mean_6h", "rolling_mean_24h", "rolling_mean_168h",
    "rolling_std_24h", "rolling_max_24h", "rolling_min_24h",
]
TARGET_COL = "consommation_gw"


if __name__ == "__main__":

    print("=" * 50)
    print("  ÉTAPE 3 — Feature Engineering")
    print("=" * 50)

    print(f"\n[1/7] Chargement de {INPUT_FILE}...")
    df = load_data(INPUT_FILE)
    print(f"      ✅ {len(df):,} lignes chargées")

    print("\n[2/7] Features calendaires cycliques (sin/cos)...")
    df = add_calendar_features(df)
    print(f"      ✅ +8 features calendaires")

    print("\n[3/7] Features météo (thermosensibilité)...")
    df = add_meteo_features(df)
    print(f"      ✅ +3 features météo")

    print("\n[4/7] Features lags (mémoire temporelle)...")
    df = add_lag_features(df)
    print(f"      ✅ +6 lags (1h → S-1)")

    print("\n[5/7] Moyennes mobiles...")
    df = add_rolling_features(df)
    print(f"      ✅ +6 moyennes mobiles")

    print("\n[6/7] Nettoyage final...")
    df = finalize(df)

    print(f"\n[7/7] Sauvegarde → {OUTPUT_FILE}")
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"      ✅ {len(df):,} lignes × {len(df.columns)} colonnes")
    print(f"      Features pour le modèle : {len(FEATURE_COLS)}")

    print("\n── Visualisation des features...")
    plot_features(df)

    print(f"\n── Aperçu des colonnes finales ──────────────")
    print(df[FEATURE_COLS[:8]].head(3).to_string(index=False))

    print("\n✅ Étape 3 terminée. Lance etape4_modeles.py ensuite.")
