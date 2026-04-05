"""
ÉTAPE 2 — Analyse Exploratoire des Données (EDA)
Consommation électrique française horaire 2020-2024
Auteur : Aminata Diallo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

INPUT_FILE  = "data_rte_brute.csv"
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
# 1. STATISTIQUES DESCRIPTIVES
# ─────────────────────────────────────────────

def stats_descriptives(df: pd.DataFrame):
    print("\n── 1. Statistiques descriptives ─────────────")
    print(f"  Lignes × colonnes : {df.shape}")
    print(f"  Période           : {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Valeurs nulles    : {df.isnull().sum().sum()}")
    print()
    print(df["consommation_gw"].describe().round(2).to_string())
    print()

    # Distribution par saison
    df["saison"] = df["month"].map({
        12: "Hiver", 1: "Hiver",  2: "Hiver",
        3 : "Printemps", 4: "Printemps", 5: "Printemps",
        6 : "Été",   7: "Été",    8: "Été",
        9 : "Automne", 10: "Automne", 11: "Automne"
    })
    print("  Moyenne par saison (GW) :")
    print(df.groupby("saison")["consommation_gw"].mean().round(2).to_string())
    print()
    return df


# ─────────────────────────────────────────────
# 2. GRAPHIQUES EDA
# ─────────────────────────────────────────────

def plot_serie_temporelle(df: pd.DataFrame):
    """Série temporelle complète + zoom sur 2 semaines."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    fig.suptitle("Consommation électrique française — Série temporelle", fontsize=13, fontweight="bold")

    # Vue annuelle (moyennes journalières pour lisibilité)
    daily = df.groupby(df["timestamp"].dt.date)["consommation_gw"].mean().reset_index()
    daily.columns = ["date", "conso"]
    axes[0].plot(daily["date"], daily["conso"], color="#1f77b4", linewidth=0.8)
    axes[0].set_title("Moyenne journalière 2020–2024")
    axes[0].set_ylabel("Consommation (GW)")
    axes[0].grid(True, alpha=0.3)

    # Zoom janvier 2024 (2 semaines horaires)
    zoom = df[(df["timestamp"] >= "2024-01-01") & (df["timestamp"] < "2024-01-15")]
    axes[1].plot(zoom["timestamp"], zoom["consommation_gw"], color="#d62728", linewidth=1)
    axes[1].set_title("Zoom horaire — 1 au 14 janvier 2024")
    axes[1].set_ylabel("Consommation (GW)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/01_serie_temporelle.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


def plot_profil_horaire(df: pd.DataFrame):
    """Profil horaire moyen : semaine vs week-end, été vs hiver."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Profil horaire de consommation", fontsize=13, fontweight="bold")

    # Semaine vs Week-end
    for label, mask, color in [
        ("Semaine",  df["is_weekend"] == 0, "#1f77b4"),
        ("Week-end", df["is_weekend"] == 1, "#ff7f0e")
    ]:
        mean_h = df[mask].groupby("hour")["consommation_gw"].mean()
        axes[0].plot(mean_h.index, mean_h.values, marker="o", markersize=4,
                     label=label, color=color, linewidth=2)
    axes[0].set_title("Semaine vs Week-end")
    axes[0].set_xlabel("Heure")
    axes[0].set_ylabel("Consommation moyenne (GW)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Été vs Hiver
    ete   = df[df["month"].isin([6, 7, 8])]
    hiver = df[df["month"].isin([12, 1, 2])]
    for label, subset, color in [
        ("Été (juin–août)",    ete,   "#2ca02c"),
        ("Hiver (déc–fév)", hiver, "#9467bd")
    ]:
        mean_h = subset.groupby("hour")["consommation_gw"].mean()
        axes[1].plot(mean_h.index, mean_h.values, marker="o", markersize=4,
                     label=label, color=color, linewidth=2)
    axes[1].set_title("Été vs Hiver")
    axes[1].set_xlabel("Heure")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/02_profil_horaire.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


def plot_saisonnalite(df: pd.DataFrame):
    """Boxplot mensuel + courbe par année."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Saisonnalité de la consommation", fontsize=13, fontweight="bold")

    # Boxplot par mois
    monthly_data = [df[df["month"] == m]["consommation_gw"].values for m in range(1, 13)]
    mois_labels  = ["Jan", "Fév", "Mar", "Avr", "Mai", "Jun",
                     "Jul", "Aoû", "Sep", "Oct", "Nov", "Déc"]
    bp = axes[0].boxplot(monthly_data, labels=mois_labels, patch_artist=True)
    colors = ["#9467bd", "#9467bd", "#1f77b4", "#1f77b4", "#2ca02c",
              "#2ca02c", "#2ca02c", "#2ca02c", "#ff7f0e", "#ff7f0e",
              "#9467bd", "#9467bd"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    axes[0].set_title("Distribution mensuelle")
    axes[0].set_ylabel("Consommation (GW)")
    axes[0].grid(True, alpha=0.3, axis="y")

    # Courbe annuelle (moyenne par semaine)
    for year, color in zip([2020, 2021, 2022, 2023, 2024],
                           ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]):
        subset = df[df["year"] == year].copy()
        weekly = subset.groupby(subset["timestamp"].dt.isocalendar().week)["consommation_gw"].mean()
        axes[1].plot(weekly.index, weekly.values, label=str(year), color=color, linewidth=1.5)
    axes[1].set_title("Profil annuel par année (semaines)")
    axes[1].set_xlabel("Semaine de l'année")
    axes[1].set_ylabel("Consommation moyenne (GW)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/03_saisonnalite.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


def plot_temperature_correlation(df: pd.DataFrame):
    """Corrélation température / consommation + thermosensibilité."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Relation température — consommation", fontsize=13, fontweight="bold")

    # Scatter global (échantillon pour lisibilité)
    sample = df.sample(5000, random_state=42)
    sc = axes[0].scatter(
        sample["temperature_c"], sample["consommation_gw"],
        c=sample["hour"], cmap="plasma", alpha=0.3, s=5
    )
    plt.colorbar(sc, ax=axes[0], label="Heure de la journée")
    axes[0].set_title("Température vs Consommation")
    axes[0].set_xlabel("Température (°C)")
    axes[0].set_ylabel("Consommation (GW)")
    axes[0].grid(True, alpha=0.3)

    # Thermosensibilité : moyenne par tranche de température
    df["temp_bin"] = pd.cut(df["temperature_c"], bins=range(-15, 35, 2))
    thermo = df.groupby("temp_bin")["consommation_gw"].mean()
    axes[1].plot(range(len(thermo)), thermo.values, color="#d62728", linewidth=2, marker="o", markersize=4)
    axes[1].set_title("Thermosensibilité (moyenne par tranche de 2°C)")
    axes[1].set_xlabel("Température croissante →")
    axes[1].set_ylabel("Consommation moyenne (GW)")
    axes[1].axvline(x=7, color="gray", linestyle="--", alpha=0.5, label="~15°C")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/04_temperature_correlation.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


def plot_distribution(df: pd.DataFrame):
    """Histogramme + boxplot par jour de semaine."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Distribution de la consommation", fontsize=13, fontweight="bold")

    # Histogramme
    axes[0].hist(df["consommation_gw"], bins=80, color="#1f77b4", edgecolor="white", linewidth=0.3)
    axes[0].axvline(df["consommation_gw"].mean(), color="#d62728", linestyle="--",
                    linewidth=2, label=f"Moyenne : {df['consommation_gw'].mean():.1f} GW")
    axes[0].set_title("Distribution globale")
    axes[0].set_xlabel("Consommation (GW)")
    axes[0].set_ylabel("Fréquence")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    # Boxplot par jour de semaine
    jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
    data_jours = [df[df["dayofweek"] == i]["consommation_gw"].values for i in range(7)]
    bp = axes[1].boxplot(data_jours, labels=jours, patch_artist=True)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#ff7f0e" if i >= 5 else "#1f77b4")
        patch.set_alpha(0.7)
    axes[1].set_title("Distribution par jour de semaine")
    axes[1].set_ylabel("Consommation (GW)")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/05_distribution.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 50)
    print("  ÉTAPE 2 — Analyse Exploratoire (EDA)")
    print("=" * 50)

    print(f"\n[1/7] Chargement de {INPUT_FILE}...")
    df = load_data(INPUT_FILE)
    print(f"      ✅ {len(df):,} lignes chargées")

    print("\n[2/7] Statistiques descriptives...")
    df = stats_descriptives(df)

    print("[3/7] Graphique : série temporelle...")
    plot_serie_temporelle(df)

    print("[4/7] Graphique : profil horaire...")
    plot_profil_horaire(df)

    print("[5/7] Graphique : saisonnalité...")
    plot_saisonnalite(df)

    print("[6/7] Graphique : corrélation température...")
    plot_temperature_correlation(df)

    print("[7/7] Graphique : distribution...")
    plot_distribution(df)

    print(f"\n✅ EDA terminée — 5 graphiques sauvegardés dans ./{OUTPUT_DIR}/")
    print("   Lance etape3_features.py ensuite.")
