"""
train.py
────────
Full training pipeline for the Athlete Cognitive Zone system.

Steps:
  1. Load & scale features
  2. PCA on fatigue signals → extract cognitive dimensions
  3. K-Means clustering → discover performance zones (unsupervised)
  4. Ridge Regression → predict performance score from fatigue features
  5. Save all plots: PCA scatter, scree plot, radar charts, regression results
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import joblib, json
from pathlib import Path
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
from scipy.stats import pearsonr

from features import (
    load_data, scale_features, run_pca, run_kmeans,
    prepare_regression_data, ALL_FEATURES, FATIGUE_FEATURES,
    PERFORMANCE_FEATURES, ZONE_NAMES, ZONE_COLORS, get_feature_descriptions
)

MODEL_DIR = Path(__file__).parent.parent / "models"
ASSETS_DIR = Path(__file__).parent.parent / "assets"
DATA_PATH = Path(__file__).parent.parent / "data" / "athlete_cognitive_performance.csv"

ZONE_PALETTE = ["#1D9E75", "#EF9F27", "#E86C3A", "#E24B4A"]
ZONE_LABELS_SHORT = ["Peak", "Optimal", "Decline", "Critical"]


def plot_pca_scatter(X_pca, true_labels, cluster_labels, df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left — true fatigue zones
    ax = axes[0]
    zone_map = {0: "A_PEAK", 1: "B_OPTIMAL", 2: "C_DECLINE", 3: "D_CRITICAL"}
    for lbl in range(4):
        mask = true_labels == lbl
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=ZONE_PALETTE[lbl], label=ZONE_LABELS_SHORT[lbl],
                   alpha=0.6, s=25, edgecolors="none")
    ax.set_xlabel("PC1 — Cognitive Alertness", fontsize=9)
    ax.set_ylabel("PC2 — Neuro-Motor Coupling", fontsize=9)
    ax.set_title("PCA — True Performance Zones", fontsize=10)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    # Right — discovered K-Means clusters
    ax = axes[1]
    for cl in range(4):
        mask = cluster_labels == cl
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=ZONE_PALETTE[cl], label=f"Cluster {cl + 1}",
                   alpha=0.6, s=25, edgecolors="none")
    ax.set_xlabel("PC1 — Cognitive Alertness", fontsize=9)
    ax.set_ylabel("PC2 — Neuro-Motor Coupling", fontsize=9)
    ax.set_title("K-Means — Discovered Clusters", fontsize=10)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Fatigue Space — PCA + Unsupervised Zone Discovery", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "pca_clusters.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("✓ PCA scatter saved → assets/pca_clusters.png")


def plot_scree(pca):
    ev = pca.explained_variance_ratio_
    cumev = np.cumsum(ev)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(range(1, len(ev) + 1), ev * 100, color="#1D9E75", alpha=0.75, width=0.5)
    ax.plot(range(1, len(ev) + 1), cumev * 100, "o--", color="#7F77DD",
            linewidth=1.8, markersize=6, label="Cumulative variance")
    for bar, val in zip(bars, ev * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", fontsize=8)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance Explained (%)")
    ax.set_title("Scree Plot — Cognitive Fatigue PCA")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "scree_plot.png", dpi=130)
    plt.close(fig)
    print("✓ Scree plot saved → assets/scree_plot.png")


def plot_zone_radar(df):
    """Radar chart comparing mean cognitive/performance signals across zones."""
    radar_features = [
        "hrv_rmssd_ms", "sustained_attention_score", "dual_task_accuracy_pct",
        "performance_score", "decision_accuracy_pct", "physical_output_pct"
    ]
    # Normalise each feature to 0-1 range for radar
    df_norm = df.copy()
    for f in radar_features:
        mn, mx = df[f].min(), df[f].max()
        df_norm[f] = (df[f] - mn) / (mx - mn)
    # Flip fatigue-direction features (higher = worse → invert)
    flip = []  # all chosen features are "higher = better"

    zone_means = df_norm.groupby("zone_label")[radar_features].mean()

    N = len(radar_features)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    labels_clean = [f.replace("_", " ").replace(" pct", " (%)").title() for f in radar_features]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for lbl in range(4):
        if lbl not in zone_means.index:
            continue
        vals = zone_means.loc[lbl].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, color=ZONE_PALETTE[lbl], linewidth=2,
                label=ZONE_LABELS_SHORT[lbl])
        ax.fill(angles, vals, color=ZONE_PALETTE[lbl], alpha=0.10)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_clean, size=8.5)
    ax.set_yticklabels([])
    ax.set_title("Performance Zone Radar — Mean Cognitive & Performance Signals",
                 size=10, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "zone_radar.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("✓ Zone radar saved → assets/zone_radar.png")


def plot_regression_results(y_test, y_pred, feature_names, coefs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Predicted vs actual
    ax = axes[0]
    ax.scatter(y_test, y_pred, alpha=0.5, s=20, color="#7F77DD", edgecolors="none")
    mn = min(y_test.min(), y_pred.min())
    mx = max(y_test.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.2, label="Perfect fit")
    ax.set_xlabel("Actual performance score")
    ax.set_ylabel("Predicted performance score")
    ax.set_title("Ridge Regression — Predicted vs Actual")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    # Coefficient plot (feature contributions)
    ax = axes[1]
    idx = np.argsort(np.abs(coefs))[::-1]
    sorted_feats = [feature_names[i].replace("_", " ") for i in idx]
    sorted_coefs = coefs[idx]
    colors = ["#1D9E75" if c > 0 else "#E24B4A" for c in sorted_coefs]
    ax.barh(sorted_feats[::-1], sorted_coefs[::-1], color=colors[::-1], height=0.6)
    ax.axvline(0, color="#aaa", linewidth=0.8)
    ax.set_xlabel("Ridge coefficient")
    ax.set_title("Feature Contributions to Performance Score")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "regression_results.png", dpi=130)
    plt.close(fig)
    print("✓ Regression results saved → assets/regression_results.png")


def plot_performance_drop(df):
    """Show how performance score drops as cognitive load increases."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for lbl in range(4):
        sub = df[df["zone_label"] == lbl]
        ax.scatter(sub["cognitive_load_score"], sub["performance_score"],
                   c=ZONE_PALETTE[lbl], label=ZONE_LABELS_SHORT[lbl],
                   alpha=0.55, s=22, edgecolors="none")
    # Overall trend line
    z = np.polyfit(df["cognitive_load_score"], df["performance_score"], 1)
    p = np.poly1d(z)
    xs = np.linspace(df["cognitive_load_score"].min(), df["cognitive_load_score"].max(), 100)
    ax.plot(xs, p(xs), "k--", linewidth=1.3, alpha=0.5, label="Trend")
    r, pval = pearsonr(df["cognitive_load_score"], df["performance_score"])
    ax.set_xlabel("Cognitive Load Score")
    ax.set_ylabel("Performance Score")
    ax.set_title(f"Cognitive Load vs Performance  (r={r:.2f})")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    for lbl in range(4):
        sub = df[df["zone_label"] == lbl]
        ax.scatter(sub["theta_alpha_ratio"], sub["reaction_time_ms"],
                   c=ZONE_PALETTE[lbl], label=ZONE_LABELS_SHORT[lbl],
                   alpha=0.55, s=22, edgecolors="none")
    r2, _ = pearsonr(df["theta_alpha_ratio"], df["reaction_time_ms"])
    ax.set_xlabel("Theta/Alpha EEG Ratio")
    ax.set_ylabel("Reaction Time (ms)")
    ax.set_title(f"EEG Fatigue Ratio vs Reaction Time  (r={r2:.2f})")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "performance_drop.png", dpi=130)
    plt.close(fig)
    print("✓ Performance drop plot saved → assets/performance_drop.png")


def main():
    ASSETS_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("  Athlete Cognitive Zone — Training Pipeline")
    print("=" * 60)

    df = load_data(DATA_PATH)

    # ── 1. Scale ──────────────────────────────────────────────────
    X_scaled, scaler = scale_features(df, ALL_FEATURES, save_scaler=True)

    # ── 2. PCA ───────────────────────────────────────────────────
    X_pca, pca, ev = run_pca(X_scaled, n_components=4)

    # ── 3. K-Means clustering ────────────────────────────────────
    cluster_labels, km = run_kmeans(X_pca, k=4)
    df["cluster"] = cluster_labels

    # ── 4. Ridge Regression ──────────────────────────────────────
    print("\n── Ridge Regression (performance score prediction) ──")
    X_tr, X_te, y_tr, y_te = prepare_regression_data(df)

    # RidgeCV auto-selects best alpha
    alphas = [0.01, 0.1, 1, 5, 10, 50, 100]
    ridge_cv = RidgeCV(alphas=alphas, cv=5)
    ridge_cv.fit(X_tr, y_tr)
    best_alpha = ridge_cv.alpha_
    print(f"  Best alpha (RidgeCV): {best_alpha}")

    ridge = Ridge(alpha=best_alpha)
    ridge.fit(X_tr, y_tr)
    y_pred = ridge.predict(X_te)

    mae = mean_absolute_error(y_te, y_pred)
    r2 = r2_score(y_te, y_pred)
    cv_r2 = cross_val_score(ridge, X_tr, y_tr, cv=5, scoring="r2").mean()

    print(f"  MAE:   {mae:.3f}")
    print(f"  R²:    {r2:.3f}")
    print(f"  CV R²: {cv_r2:.3f}")

    joblib.dump(ridge, MODEL_DIR / "ridge_regression.pkl")
    print("✓ Ridge model saved → models/ridge_regression.pkl")

    # ── 5. Save metrics ──────────────────────────────────────────
    metrics = {
        "pca_explained_variance": [round(float(v), 4) for v in ev],
        "pca_cumulative": round(float(sum(ev)), 4),
        "ridge": {
            "best_alpha": float(best_alpha),
            "mae": round(float(mae), 3),
            "r2_test": round(float(r2), 3),
            "r2_cv": round(float(cv_r2), 3),
        }
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("✓ Metrics saved → models/metrics.json")

    # ── 6. Plots ─────────────────────────────────────────────────
    print("\n── Generating visualisations ──")
    plot_pca_scatter(X_pca, df["zone_label"].values, cluster_labels, df)
    plot_scree(pca)
    plot_zone_radar(df)
    plot_regression_results(y_te, y_pred, ALL_FEATURES, ridge.coef_)
    plot_performance_drop(df)

    print("\n✓ All done! Models + plots saved.")


if __name__ == "__main__":
    main()
