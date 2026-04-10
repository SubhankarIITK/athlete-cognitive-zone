"""
features.py
───────────
Feature engineering, PCA dimensionality reduction, and K-Means clustering
for the athlete cognitive zone pipeline.

Pipeline:
  1. Load raw athlete CSV
  2. Separate cognitive fatigue features from performance features
  3. Standardise with StandardScaler
  4. PCA — reduce fatigue space to principal components
  5. K-Means clustering (k=4) — unsupervised zone discovery
  6. Ridge regression setup — predict performance drop from fatigue features
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import joblib

DATA_PATH = Path(__file__).parent.parent / "data" / "athlete_cognitive_performance.csv"
MODEL_DIR = Path(__file__).parent.parent / "models"

# Cognitive fatigue signals (inputs)
FATIGUE_FEATURES = [
    "theta_alpha_ratio",
    "hrv_rmssd_ms",
    "cognitive_load_score",
    "reaction_time_ms",
    "sustained_attention_score",
    "dual_task_accuracy_pct",
    "mental_fatigue_borg",
    "cognitive_recovery_index",
    "neuro_motor_index",
]

# Performance outcomes (targets)
PERFORMANCE_FEATURES = [
    "performance_score",
    "decision_accuracy_pct",
    "physical_output_pct",
    "error_rate_pct",
    "performance_efficiency",
]

# All features for modelling
ALL_FEATURES = FATIGUE_FEATURES

TARGET = "performance_score"
ZONE_TARGET = "zone_label"

ZONE_NAMES = ["Peak (Zone A)", "Optimal (Zone B)", "Decline (Zone C)", "Critical (Zone D)"]
ZONE_COLORS = ["#1D9E75", "#EF9F27", "#E86C3A", "#E24B4A"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"✓ Loaded {len(df)} athlete sessions, {df.shape[1]} columns")
    return df


def scale_features(df: pd.DataFrame, features: list, save_scaler: bool = True):
    X = df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_df = pd.DataFrame(X_scaled, columns=features, index=df.index)
    if save_scaler:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
        print("✓ Scaler saved → models/scaler.pkl")
    return X_df, scaler


def run_pca(X_scaled: pd.DataFrame, n_components: int = 4) -> tuple:
    """
    PCA on fatigue feature space.
    Returns: transformed array, PCA object, explained variance.
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    ev = pca.explained_variance_ratio_
    print(f"\n✓ PCA ({n_components} components)")
    print(f"  Explained variance: {[f'{v*100:.1f}%' for v in ev]}")
    print(f"  Cumulative: {sum(ev)*100:.1f}%")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pca, MODEL_DIR / "pca.pkl")
    return X_pca, pca, ev


def run_kmeans(X_pca: np.ndarray, k: int = 4) -> tuple:
    """
    K-Means clustering on PCA-reduced fatigue space.
    Returns: cluster labels, fitted KMeans object.
    """
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    cluster_labels = km.fit_predict(X_pca)
    joblib.dump(km, MODEL_DIR / "kmeans.pkl")
    print(f"\n✓ K-Means (k={k}) fitted, inertia: {km.inertia_:.2f}")
    return cluster_labels, km


def prepare_regression_data(df: pd.DataFrame, test_size: float = 0.2):
    """
    Prepare train/test split for Ridge regression (performance score prediction).
    """
    X = df[ALL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    return X_train, X_test, y_train, y_test


def get_feature_descriptions() -> dict:
    return {
        "theta_alpha_ratio": "EEG theta/alpha band ratio — rises with mental fatigue",
        "hrv_rmssd_ms": "Heart rate variability (RMSSD ms) — drops under stress/fatigue",
        "cognitive_load_score": "Composite cognitive load index (0–100)",
        "reaction_time_ms": "Simple reaction time in ms — slows with fatigue",
        "sustained_attention_score": "Sustained attention performance (0–100)",
        "dual_task_accuracy_pct": "Accuracy under cognitive dual-task load (%)",
        "mental_fatigue_borg": "Borg CR10 perceived mental fatigue (0–20)",
        "cognitive_recovery_index": "Derived: HRV + attention − theta composite",
        "neuro_motor_index": "Derived: cognitive-motor coupling score",
        "performance_score": "Overall sports performance (0–100)",
        "decision_accuracy_pct": "% correct tactical decisions during play",
        "physical_output_pct": "% of athlete's maximum physical output",
        "error_rate_pct": "% errors in task/play execution",
        "performance_efficiency": "Performance score per unit cognitive load",
    }


if __name__ == "__main__":
    df = load_data()
    X_scaled, scaler = scale_features(df, ALL_FEATURES)
    X_pca, pca, ev = run_pca(X_scaled, n_components=4)
    cluster_labels, km = run_kmeans(X_pca)
    print(f"\nCluster distribution: {pd.Series(cluster_labels).value_counts().sort_index().to_dict()}")
