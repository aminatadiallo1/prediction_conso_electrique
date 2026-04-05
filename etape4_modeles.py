"""
ÉTAPE 4 — Entraînement et Évaluation des Modèles
XGBoost vs Random Forest vs Ridge — Split temporel strict
Auteur : Aminata Diallo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

INPUT_FILE  = "data_features.csv"
OUTPUT_DIR  = "eda_outputs"
MODELS_DIR  = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURE_COLS = [
    "hour", "dayofweek", "month", "year", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "dow_sin", "dow_cos", "woy_sin", "woy_cos",
    "temperature_c", "temp_below_15", "temp_squared", "temp_cat",
    "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_48h", "lag_168h",
    "rolling_mean_6h", "rolling_mean_24h", "rolling_mean_168h",
    "rolling_std_24h", "rolling_max_24h", "rolling_min_24h",
]
TARGET_COL = "consommation_gw"


# ─────────────────────────────────────────────
# 0. CHARGEMENT
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


# ─────────────────────────────────────────────
# 1. SPLIT TEMPOREL (pas de data leakage !)
# ─────────────────────────────────────────────

def temporal_split(df: pd.DataFrame, ratio: float = 0.80):
    """
    Split temporel strict : les données de test sont APRÈS les données d'entraînement.
    Un split aléatoire (train_test_split classique) ferait du data leakage
    car le modèle verrait des données futures pendant l'entraînement.
    """
    split_idx  = int(len(df) * ratio)
    df_train   = df.iloc[:split_idx]
    df_test    = df.iloc[split_idx:]

    X_train = df_train[FEATURE_COLS]
    y_train = df_train[TARGET_COL]
    X_test  = df_test[FEATURE_COLS]
    y_test  = df_test[TARGET_COL]

    print(f"  Train : {df_train['timestamp'].min().date()} → {df_train['timestamp'].max().date()} ({len(df_train):,} obs)")
    print(f"  Test  : {df_test['timestamp'].min().date()}  → {df_test['timestamp'].max().date()}  ({len(df_test):,} obs)")

    return X_train, X_test, y_train, y_test, df_train, df_test


# ─────────────────────────────────────────────
# 2. DÉFINITION DES MODÈLES
# ─────────────────────────────────────────────

def get_models() -> dict:
    return {
        "XGBoost": xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42
        ),
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10.0))
        ])
    }


# ─────────────────────────────────────────────
# 3. ENTRAÎNEMENT + ÉVALUATION
# ─────────────────────────────────────────────

def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE"  : round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE" : round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
        "R²"   : round(r2_score(y_true, y_pred), 4),
        "MAPE" : round(np.mean(np.abs((y_true - y_pred) / y_true)) * 100, 2),
    }


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    results    = {}
    trained    = {}
    predictions = {}

    for name, model in models.items():
        print(f"\n  ── {name} ──────────────────────────")
        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test  = model.predict(X_test)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics  = evaluate(y_test,  y_pred_test)

        print(f"  Train  → MAE: {train_metrics['MAE']} GW | R²: {train_metrics['R²']}")
        print(f"  Test   → MAE: {test_metrics['MAE']} GW  | R²: {test_metrics['R²']} | MAPE: {test_metrics['MAPE']}%")

        # Détection overfitting
        gap = train_metrics["R²"] - test_metrics["R²"]
        if gap > 0.05:
            print(f"  ⚠️  Possible overfitting (gap R² train/test = {gap:.3f})")
        else:
            print(f"  ✅ Pas d'overfitting (gap R² = {gap:.3f})")

        results[name]     = {"train": train_metrics, "test": test_metrics}
        trained[name]     = model
        predictions[name] = y_pred_test

    return trained, results, predictions


# ─────────────────────────────────────────────
# 4. IMPORTANCE DES FEATURES (XGBoost)
# ─────────────────────────────────────────────

def plot_feature_importance(model_xgb, top_n: int = 15):
    fi = pd.DataFrame({
        "feature"    : FEATURE_COLS,
        "importance" : model_xgb.feature_importances_
    }).sort_values("importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(fi["feature"], fi["importance"], color="#1f77b4")
    ax.set_title(f"XGBoost — Top {top_n} features les plus importantes", fontweight="bold")
    ax.set_xlabel("Importance (gain)")
    ax.grid(True, alpha=0.3, axis="x")
    for bar, val in zip(bars, fi["importance"]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/07_feature_importance.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


# ─────────────────────────────────────────────
# 5. GRAPHIQUES DE COMPARAISON
# ─────────────────────────────────────────────

def plot_predictions(y_test, predictions, n_display: int = 336):
    """Prédit vs réel sur les n_display dernières heures du test."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle("Prédictions vs Valeurs réelles", fontsize=13, fontweight="bold")

    idx    = np.arange(n_display)
    y_real = y_test.values[-n_display:]

    # Vue globale
    axes[0].plot(idx, y_real, label="Réel", color="#1f77b4", linewidth=1.5)
    axes[0].plot(idx, predictions["XGBoost"][-n_display:],
                 label="XGBoost", color="#d62728", linewidth=1.2, linestyle="--")
    axes[0].plot(idx, predictions["Random Forest"][-n_display:],
                 label="Random Forest", color="#2ca02c", linewidth=1.2, linestyle=":")
    axes[0].set_title(f"Comparaison sur {n_display} heures (jeu de test)")
    axes[0].set_ylabel("Consommation (GW)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Erreurs XGBoost
    errors = y_real - predictions["XGBoost"][-n_display:]
    axes[1].bar(idx, errors, color=np.where(errors > 0, "#1f77b4", "#d62728"),
                alpha=0.6, width=1)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].axhline(errors.mean(), color="#ff7f0e", linestyle="--",
                    label=f"Erreur moyenne : {errors.mean():.2f} GW")
    axes[1].set_title("Résidus XGBoost (réel − prédit)")
    axes[1].set_ylabel("Erreur (GW)")
    axes[1].set_xlabel("Heures (jeu de test)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/08_predictions_vs_reel.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


def plot_comparaison_modeles(results: dict):
    """Tableau comparatif des métriques."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Comparaison des modèles — Jeu de test", fontsize=13, fontweight="bold")

    models = list(results.keys())
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    # MAE
    maes = [results[m]["test"]["MAE"] for m in models]
    axes[0].bar(models, maes, color=colors, alpha=0.8)
    axes[0].set_title("MAE (↓ meilleur)")
    axes[0].set_ylabel("GW")
    for i, v in enumerate(maes):
        axes[0].text(i, v + 0.02, f"{v}", ha="center", fontweight="bold")
    axes[0].grid(True, alpha=0.3, axis="y")

    # R²
    r2s = [results[m]["test"]["R²"] for m in models]
    axes[1].bar(models, r2s, color=colors, alpha=0.8)
    axes[1].set_title("R² (↑ meilleur)")
    axes[1].set_ylim(0.8, 1.0)
    for i, v in enumerate(r2s):
        axes[1].text(i, v + 0.001, f"{v}", ha="center", fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/09_comparaison_modeles.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Sauvegardé : {path}")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 50)
    print("  ÉTAPE 4 — Entraînement des modèles")
    print("=" * 50)

    print(f"\n[1/6] Chargement de {INPUT_FILE}...")
    df = load_data(INPUT_FILE)
    print(f"      ✅ {len(df):,} lignes, {len(FEATURE_COLS)} features")

    print("\n[2/6] Split temporel (80% train / 20% test)...")
    X_train, X_test, y_train, y_test, df_train, df_test = temporal_split(df)

    print("\n[3/6] Entraînement et évaluation...")
    models   = get_models()
    trained, results, predictions = train_and_evaluate(
        models, X_train, X_test, y_train, y_test
    )

    print("\n\n── Tableau récapitulatif (test) ──────────────")
    print(f"{'Modèle':<16} {'MAE':>6} {'RMSE':>6} {'R²':>7} {'MAPE':>7}")
    print("─" * 46)
    for name, res in results.items():
        m = res["test"]
        print(f"{name:<16} {m['MAE']:>6} {m['RMSE']:>6} {m['R²']:>7} {m['MAPE']:>6}%")

    print("\n[4/6] Importance des features (XGBoost)...")
    plot_feature_importance(trained["XGBoost"])

    print("\n[5/6] Graphiques prédictions et comparaison...")
    plot_predictions(y_test, predictions)
    plot_comparaison_modeles(results)

    print("\n[6/6] Sauvegarde des modèles entraînés...")
    for name, model in trained.items():
        fname = name.lower().replace(" ", "_")
        joblib.dump(model, f"{MODELS_DIR}/{fname}.pkl")
        print(f"  ✅ {MODELS_DIR}/{fname}.pkl")

    print("\n✅ Étape 4 terminée !")
    print("   Modèles sauvegardés dans ./models/")
    print("   Graphiques dans ./eda_outputs/")
