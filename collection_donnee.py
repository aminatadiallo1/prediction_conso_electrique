"""
ÉTAPE 1 — Collecte / Génération des données
Simulation de données RTE-like (consommation électrique française horaire)
→ Même structure que la vraie API RTE, branching facile ensuite.
Auteur : Aminata Diallo
"""

import pandas as pd
import numpy as np
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DATE_START  = "2020-01-01"
DATE_END    = "2024-12-31"
OUTPUT_FILE = "data_rte_brute.csv"
SEED        = 42


# ─────────────────────────────────────────────
# 1. GÉNÉRATION DES DONNÉES
# ─────────────────────────────────────────────

def generate_rte_like_data(start: str, end: str, seed: int = 42) -> pd.DataFrame:
    """
    Génère des données horaires de consommation électrique française
    avec les mêmes patterns que les vraies données RTE :
      - profil horaire (courbe de charge)
      - saisonnalité (hiver > été)
      - thermosensibilité (chauffage électrique)
      - effet week-end et jours fériés
      - tendance baisse légère (efficacité énergétique)
    """
    np.random.seed(seed)

    dates = pd.date_range(start=start, end=end, freq="H", tz="Europe/Paris")
    n     = len(dates)
    df    = pd.DataFrame({"timestamp": dates})

    # ── Variables calendaires
    df["hour"]       = df["timestamp"].dt.hour
    df["dayofweek"]  = df["timestamp"].dt.dayofweek   # 0 = lundi
    df["month"]      = df["timestamp"].dt.month
    df["year"]       = df["timestamp"].dt.year
    df["dayofyear"]  = df["timestamp"].dt.dayofyear
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # ── Profil horaire typique France (% de la charge journalière)
    hour_profile = np.array([
        38, 36, 35, 34, 33, 34,   # 0h–5h   nuit creuse
        36, 42, 52, 58, 60, 61,   # 6h–11h  montée matin
        60, 58, 56, 57, 58, 62,   # 12h–17h après-midi
        68, 72, 70, 65, 58, 48    # 18h–23h pointe soir
    ])
    hourly = hour_profile[df["hour"].values]

    # ── Saisonnalité (hiver ~75 GW, été ~45 GW)
    seasonal = 15 * np.cos(2 * np.pi * (df["dayofyear"] - 15) / 365) + 55

    # ── Température synthétique corrélée à la saison
    temp_base  = -12 * np.cos(2 * np.pi * (df["dayofyear"] - 15) / 365) + 12
    temp_noise = np.random.normal(0, 3, n)
    df["temperature_c"] = np.round(temp_base.values + temp_noise, 1)

    # ── Thermosensibilité : +1,2 GW par degré sous 15°C (chauffage électrique)
    thermo = np.maximum(0, (15 - df["temperature_c"]) * 1.2)

    # ── Effet week-end (−10% de consommation)
    weekend_effect = np.where(df["is_weekend"] == 1, -0.10, 0.0)

    # ── Tendance baisse légère (−0,5%/an, efficacité énergétique)
    year_offset = df["year"] - 2020
    trend = 1 - 0.005 * year_offset.values

    # ── Jours fériés français
    holidays = []
    for y in range(2020, 2025):
        holidays += [
            f"{y}-01-01", f"{y}-05-01", f"{y}-05-08",
            f"{y}-07-14", f"{y}-08-15", f"{y}-11-01",
            f"{y}-11-11", f"{y}-12-25"
        ]
    df["is_holiday"] = df["timestamp"].dt.strftime("%Y-%m-%d").isin(holidays).astype(int)
    holiday_effect   = np.where(df["is_holiday"] == 1, -0.12, 0.0)

    # ── Consommation finale (GW)
    noise = np.random.normal(0, 1.5, n)
    df["consommation_gw"] = np.round(
        (hourly / 100 * seasonal.values + thermo + noise)
        * (1 + weekend_effect + holiday_effect)
        * trend,
        3
    )
    df["consommation_gw"]  = df["consommation_gw"].clip(25, 90)
    df["consommation_mw"]  = (df["consommation_gw"] * 1000).round(0).astype(int)

    return df[["timestamp", "consommation_mw", "consommation_gw",
               "temperature_c", "hour", "dayofweek", "month",
               "year", "is_weekend", "is_holiday"]]


# ─────────────────────────────────────────────
# 2. VÉRIFICATION QUALITÉ
# ─────────────────────────────────────────────

def check_data_quality(df: pd.DataFrame):
    print("\n── Rapport qualité ──────────────────────────")
    print(f"  Période       : {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Observations  : {len(df):,}")
    print(f"  Valeurs nulles: {df['consommation_gw'].isna().sum()}")
    print(f"  Min conso     : {df['consommation_gw'].min():.1f} GW")
    print(f"  Max conso     : {df['consommation_gw'].max():.1f} GW")
    print(f"  Moyenne       : {df['consommation_gw'].mean():.1f} GW")
    print(f"  Écart-type    : {df['consommation_gw'].std():.1f} GW")
    print("─────────────────────────────────────────────\n")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 50)
    print("  ÉTAPE 1 — Génération données RTE-like")
    print("=" * 50)

    print(f"\n[1/3] Génération des données ({DATE_START} → {DATE_END})...")
    df = generate_rte_like_data(DATE_START, DATE_END, seed=SEED)
    print(f"      ✅ {len(df):,} observations générées")

    print("\n[2/3] Vérification qualité...")
    check_data_quality(df)

    print(f"[3/3] Sauvegarde → {OUTPUT_FILE}")
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"      ✅ Fichier sauvegardé ({os.path.getsize(OUTPUT_FILE) / 1024:.0f} Ko)")

    print("\n── Aperçu des 5 premières lignes ────────────")
    print(df.head().to_string(index=False))
    print("\n✅ Étape 1 terminée. Lance etape2_eda.py ensuite.")
