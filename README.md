# ⚡ Prédiction de Consommation Électrique — France

> Projet Data Science · Aminata Diallo · Master 1 Cybersécurité & Science des Données · Université Paris 8

---

## 🎯 Objectif

Prédire la consommation électrique française heure par heure à l'horizon **72h**, en s'appuyant sur des données horaires 2020–2024 inspirées de l'API **RTE Open Data**.

Le projet compare trois modèles de Machine Learning (**XGBoost**, **Random Forest**, **Ridge**) sur un split temporel strict, et expose les résultats dans un **dashboard Streamlit interactif**.

---

## 📊 Résultats

| Modèle | MAE (GW) | RMSE (GW) | R² | MAPE |
|---|---|---|---|---|
| **XGBoost** | **0.898** | **1.310** | **0.9876** | **2.44%** |
| Random Forest | 1.058 | 1.563 | 0.9824 | 2.85% |
| Ridge | 1.550 | 2.021 | 0.9705 | 4.47% |

> XGBoost explique **98.76%** de la variance de consommation avec une erreur moyenne de **0.9 GW** sur des valeurs allant de 25 à 78 GW.

---

## 🏗️ Architecture du projet

```
prediction_conso_electrique/
│
├── etape1_collecte.py      # Génération des données RTE-like
├── etape2_eda.py           # Analyse exploratoire (5 graphiques)
├── etape3_features.py      # Feature engineering (30 features)
├── etape4_modeles.py       # Entraînement et évaluation des modèles
├── etape5_prevision.py     # Prévision récursive 72h
├── app.py                  # Dashboard Streamlit interactif
│
├── data_rte_brute.csv      # Données brutes générées (étape 1)
├── data_features.csv       # Données enrichies (étape 3)
├── prevision_72h.csv       # Prévisions 72h (étape 5)
│
├── models/
│   ├── xgboost.pkl
│   ├── random_forest.pkl
│   └── ridge.pkl
│
└── eda_outputs/            # 10 graphiques d'analyse
    ├── 01_serie_temporelle.png
    ├── 02_profil_horaire.png
    ├── 03_saisonnalite.png
    ├── 04_temperature_correlation.png
    ├── 05_distribution.png
    ├── 06_features.png
    ├── 07_feature_importance.png
    ├── 08_predictions_vs_reel.png
    ├── 09_comparaison_modeles.png
    └── 10_prevision_72h.png
```

---

## 🔧 Pipeline ML — Étape par étape

### Étape 1 — Collecte des données
- Données horaires simulées fidèles aux patterns RTE (profil journalier, saisonnalité, thermosensibilité)
- **43 825 observations** de janvier 2020 à décembre 2024
- Variables : consommation (MW/GW), température, calendaire

### Étape 2 — Analyse exploratoire (EDA)
- Série temporelle complète + zoom horaire
- Profil journalier : semaine vs week-end, été vs hiver
- Saisonnalité mensuelle et annuelle
- Corrélation température / consommation

### Étape 3 — Feature Engineering
30 features construites en 4 groupes :

| Groupe | Features | Pourquoi |
|---|---|---|
| Calendaire cyclique | `hour_sin/cos`, `month_sin/cos`, `dow_sin/cos` | Capturer la périodicité sans discontinuité |
| Météo | `temp_below_15`, `temp_squared`, `temp_cat` | Thermosensibilité du chauffage électrique |
| Lags | `lag_1h`, `lag_24h`, `lag_48h`, `lag_168h` | Mémoire temporelle (J-1, J-2, S-1) |
| Moyennes mobiles | `rolling_mean_24h`, `rolling_std_24h`... | Tendances et volatilité récentes |

### Étape 4 — Entraînement des modèles
- **Split temporel strict 80/20** (pas de data leakage)
- Train : 2020–2024 jan · Test : 2024 jan–déc
- Détection automatique de l'overfitting (gap R² train/test)
- Sauvegarde des modèles en `.pkl`

### Étape 5 — Prévision 72h
- Prévision **récursive** : chaque prédiction devient un lag pour la suivante
- **Intervalle de confiance** croissant avec l'horizon : `RMSE × √h`
- Sauvegarde dans `prevision_72h.csv`

### Étape 6 — Dashboard Streamlit
4 onglets interactifs :
- 🔍 Prédictions vs Réel (résidus + scatter réel/prédit)
- 🔮 Prévision 72h avec intervalle de confiance
- 🏆 Importance des features
- 📊 Analyse EDA (profil horaire, saisonnalité, température)

---

## 🚀 Installation et lancement

```bash
# 1. Cloner le repo
git clone https://github.com/ton-username/prediction-conso-electrique.git
cd prediction-conso-electrique

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer les étapes dans l'ordre
python etape1_collecte.py
python etape2_eda.py
python etape3_features.py
python etape4_modeles.py
python etape5_prevision.py

# 4. Lancer le dashboard
streamlit run app.py
```

---

## 📦 Dépendances

```
pandas
numpy
matplotlib
plotly
scikit-learn
xgboost
streamlit
joblib
```

---

## 🔌 Connexion à la vraie API RTE

Ce projet utilise des données simulées. Pour brancher la vraie API RTE Open Data :

1. Créer un compte sur [data.rte-france.com](https://data.rte-france.com)
2. Créer une application → obtenir `client_id` et `client_secret`
3. Créer un fichier `.env` :
```
RTE_CLIENT_ID=ton_client_id
RTE_CLIENT_SECRET=ton_client_secret
```
4. Remplacer la fonction `generate_rte_like_data()` dans `etape1_collecte.py` par les appels API (structure identique)

---

## 👩‍💻 Auteure

**Aminata Diallo**  
Master 1 Cybersécurité et Science des Données — Université Paris 8  
📧 aminatadiallopro10@gmail.com

---

## 🔗 Projets connexes

- [Assistant IA Multi-Agent — Données Énergétiques](https://github.com/ton-username/assistant-ia-multi-agent) — Architecture multi-agent avec LangGraph, MCP et RAG documentaire
