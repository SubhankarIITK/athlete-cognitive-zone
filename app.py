"""
app.py — Athlete Cognitive Zone Dashboard
──────────────────────────────────────────
Interactive Streamlit app for:
  • Athlete Zone Profiler — input signals → zone prediction + radar chart
  • Zone Explorer — visualise PCA clusters and zone separation
  • Performance Impact — regression insights, fatigue vs performance curves
  • Cohort Analysis — compare zones across sports, age groups
  • Model Insights — PCA loadings, regression coefficients

Run: streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib, json
from features import (
    ALL_FEATURES, FATIGUE_FEATURES, PERFORMANCE_FEATURES,
    ZONE_NAMES, ZONE_COLORS, get_feature_descriptions
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ZONE-Z | Athlete Cognitive Performance",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DIR = Path(__file__).parent / "models"
ASSETS_DIR = Path(__file__).parent / "assets"

ZONE_PALETTE = ["#1D9E75", "#EF9F27", "#E86C3A", "#E24B4A"]
ZONE_LABELS = ["Peak (A)", "Optimal (B)", "Decline (C)", "Critical (D)"]
ZONE_LABELS_SHORT = ["Peak", "Optimal", "Decline", "Critical"]
ZONE_ICONS = ["🟢", "🟡", "🟠", "🔴"]

st.markdown("""
<style>
  .zone-card {
    border-radius: 12px; padding: 1.2rem 1.5rem;
    border: 2px solid; margin-bottom: 1rem;
    font-family: sans-serif;
  }
  .zone-title { font-size: 1.6rem; font-weight: 700; }
  .zone-sub { font-size: 0.9rem; opacity: 0.8; margin-top: 4px; }
  .metric-row { display: flex; gap: 1rem; margin-top: 1rem; flex-wrap: wrap; }
  .mini-metric { background: rgba(255,255,255,0.15); border-radius: 8px;
                 padding: 0.5rem 0.8rem; min-width: 90px; }
  .mini-label { font-size: 11px; opacity: 0.75; }
  .mini-val { font-size: 1.1rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    pca = joblib.load(MODEL_DIR / "pca.pkl")
    km = joblib.load(MODEL_DIR / "kmeans.pkl")
    ridge = joblib.load(MODEL_DIR / "ridge_regression.pkl")
    with open(MODEL_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return scaler, pca, km, ridge, metrics


@st.cache_data
def load_dataset():
    path = Path(__file__).parent / "data" / "athlete_cognitive_performance.csv"
    df = pd.read_csv(path)
    df["zone_name"] = df["zone_label"].map(dict(enumerate(ZONE_LABELS_SHORT)))
    return df


def predict_zone(feats: dict, scaler, pca, km, ridge) -> tuple:
    X = pd.DataFrame([feats])[ALL_FEATURES]
    X_s = scaler.transform(X)
    X_pca = pca.transform(X_s)
    cluster = int(km.predict(X_pca)[0])
    perf_pred = float(ridge.predict(X_s)[0])
    return cluster, perf_pred, X_pca[0]


def radar_chart(values: list, labels: list, zone: int) -> go.Figure:
    N = len(values)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    vals = values + values[:1]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals, theta=labels + [labels[0]],
        fill="toself", fillcolor=ZONE_PALETTE[zone] + "33",
        line=dict(color=ZONE_PALETTE[zone], width=2.5),
        name=ZONE_LABELS_SHORT[zone],
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False),
            angularaxis=dict(tickfont=dict(size=10)),
        ),
        showlegend=False,
        height=320,
        margin=dict(t=20, b=20, l=30, r=30),
    )
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ⚡ ZONE-Z")
st.sidebar.caption("Athlete Cognitive Performance System — NeuralPort")

page = st.sidebar.radio("Navigation", [
    "Athlete Profiler",
    "Zone Explorer",
    "Performance Impact",
    "Cohort Analysis",
    "Model Insights",
], index=0)

try:
    scaler, pca, km, ridge, metrics = load_models()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False
    st.sidebar.error("Run `python src/train.py` first.")

df = load_dataset()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: ATHLETE PROFILER
# ══════════════════════════════════════════════════════════════════════════════
if page == "Athlete Profiler":
    st.title("⚡ Athlete Cognitive Zone Profiler")
    st.caption("Input neurofeedback & cognitive signals to identify performance zone and predict score.")

    desc = get_feature_descriptions()
    col_l, col_r = st.columns([1.4, 1])

    with col_l:
        st.markdown("**Cognitive Fatigue Signals**")
        c1, c2 = st.columns(2)
        with c1:
            theta_alpha = st.slider("Theta/Alpha EEG ratio", 0.4, 3.0, 0.9, 0.05,
                                    help=desc["theta_alpha_ratio"])
            hrv = st.slider("HRV RMSSD (ms)", 10.0, 85.0, 65.0, 1.0,
                            help=desc["hrv_rmssd_ms"])
            cog_load = st.slider("Cognitive load score", 5, 98, 22,
                                 help=desc["cognitive_load_score"])
            rt = st.slider("Reaction time (ms)", 180, 510, 215,
                           help=desc["reaction_time_ms"])
            att = st.slider("Sustained attention (0–100)", 20, 98, 88,
                            help=desc["sustained_attention_score"])
        with c2:
            dual = st.slider("Dual-task accuracy (%)", 28, 97, 90,
                             help=desc["dual_task_accuracy_pct"])
            borg = st.slider("Mental fatigue Borg (0–20)", 0, 20, 8,
                             help=desc["mental_fatigue_borg"])

    # Derived features
    cri = round(float(np.clip((hrv/80)*0.4 + (att/100)*0.4 - (theta_alpha/2.8)*0.2, 0, 1)), 4)
    nmi = round(float(np.clip((1 - rt/500)*0.5 + (dual/100)*0.5, 0, 1)), 4)

    feats = {
        "theta_alpha_ratio": theta_alpha, "hrv_rmssd_ms": hrv,
        "cognitive_load_score": cog_load, "reaction_time_ms": rt,
        "sustained_attention_score": att, "dual_task_accuracy_pct": dual,
        "mental_fatigue_borg": borg,
        "cognitive_recovery_index": cri, "neuro_motor_index": nmi,
    }

    with col_r:
        if models_loaded:
            zone, perf, pca_coords = predict_zone(feats, scaler, pca, km, ridge)
            col = ZONE_PALETTE[zone]

            st.markdown(f"""
            <div class="zone-card" style="border-color:{col}; background:{col}18; color:{col}">
              <div class="zone-title">{ZONE_ICONS[zone]} {ZONE_LABELS[zone]}</div>
              <div class="zone-sub">Predicted performance zone</div>
              <div class="metric-row">
                <div class="mini-metric">
                  <div class="mini-label">Perf. score</div>
                  <div class="mini-val">{perf:.0f}/100</div>
                </div>
                <div class="mini-metric">
                  <div class="mini-label">Recovery index</div>
                  <div class="mini-val">{cri:.2f}</div>
                </div>
                <div class="mini-metric">
                  <div class="mini-label">Neuro-motor</div>
                  <div class="mini-val">{nmi:.2f}</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Radar chart
            radar_vals = [
                min(100, hrv / 80 * 100),
                att,
                dual,
                min(100, (1 - theta_alpha / 3) * 100),
                min(100, (1 - borg / 20) * 100),
                nmi * 100,
            ]
            radar_labels = ["HRV", "Attention", "Dual-Task", "EEG Alertness", "Low Fatigue", "Neuro-Motor"]
            st.plotly_chart(radar_chart(radar_vals, radar_labels, zone), use_container_width=True)

            # Recommendation
            recs = [
                "Athlete is in peak cognitive state. Ideal for high-stakes competition.",
                "Good cognitive state. Maintain current load — watch for decline signs.",
                "Cognitive decline detected. Reduce tactical complexity, increase recovery.",
                "Critical fatigue. Immediate rest recommended. Risk of injury elevated.",
            ]
            st.info(f"**Coach recommendation:** {recs[zone]}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: ZONE EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Zone Explorer":
    st.title("🔭 Zone Explorer — PCA Feature Space")
    st.caption("Visualise how athletes cluster in cognitive fatigue space.")

    tab1, tab2 = st.tabs(["2D PCA Scatter", "Zone Distributions"])

    with tab1:
        if (ASSETS_DIR / "pca_clusters.png").exists():
            st.image(str(ASSETS_DIR / "pca_clusters.png"), use_container_width=True)

        feat_x = st.selectbox("X axis (raw feature)", ALL_FEATURES, index=2)
        feat_y = st.selectbox("Y axis (raw feature)", ALL_FEATURES, index=0)

        fig = px.scatter(df, x=feat_x, y=feat_y, color="zone_name",
                         color_discrete_sequence=ZONE_PALETTE,
                         opacity=0.65, height=400,
                         labels={feat_x: feat_x.replace("_", " "), feat_y: feat_y.replace("_", " ")})
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        feat_dist = st.selectbox("Feature to compare", ALL_FEATURES)
        fig2 = go.Figure()
        for i, zname in enumerate(ZONE_LABELS_SHORT):
            sub = df[df["zone_label"] == i][feat_dist]
            fig2.add_trace(go.Violin(
                y=sub, name=zname, fillcolor=ZONE_PALETTE[i] + "88",
                line_color=ZONE_PALETTE[i], box_visible=True,
                meanline_visible=True, opacity=0.85,
            ))
        fig2.update_layout(
            height=380, plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title=feat_dist.replace("_", " "),
            margin=dict(t=20)
        )
        st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: PERFORMANCE IMPACT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Performance Impact":
    st.title("📉 Cognitive Fatigue → Performance Impact")

    if (ASSETS_DIR / "performance_drop.png").exists():
        st.image(str(ASSETS_DIR / "performance_drop.png"), use_container_width=True)

    if (ASSETS_DIR / "regression_results.png").exists():
        st.image(str(ASSETS_DIR / "regression_results.png"), use_container_width=True)

    if models_loaded:
        c1, c2, c3 = st.columns(3)
        c1.metric("Ridge R²", f"{metrics['ridge']['r2_test']:.3f}")
        c2.metric("CV R²", f"{metrics['ridge']['r2_cv']:.3f}")
        c3.metric("MAE", f"{metrics['ridge']['mae']:.2f} pts")

    if (ASSETS_DIR / "zone_radar.png").exists():
        st.subheader("Zone Radar — Mean Signal Profiles")
        st.image(str(ASSETS_DIR / "zone_radar.png"), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: COHORT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Cohort Analysis":
    st.title("🏅 Cohort Analysis")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Zone distribution by sport")
        sport_zone = df.groupby(["sport", "zone_name"]).size().reset_index(name="count")
        fig = px.bar(sport_zone, x="sport", y="count", color="zone_name",
                     color_discrete_sequence=ZONE_PALETTE,
                     barmode="stack", height=360)
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20),
                          xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Performance score by zone & experience")
        fig2 = px.scatter(df, x="experience_years", y="performance_score",
                          color="zone_name", color_discrete_sequence=ZONE_PALETTE,
                          opacity=0.6, height=360,
                          trendline="ols",
                          labels={"experience_years": "Experience (years)",
                                  "performance_score": "Performance score"})
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Zone summary statistics")
    summary = df.groupby("zone_name")[
        ["performance_score", "reaction_time_ms", "hrv_rmssd_ms",
         "theta_alpha_ratio", "cognitive_load_score"]
    ].mean().round(2)
    summary.index.name = "Zone"
    st.dataframe(summary, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Insights":
    st.title("🧪 Model Insights")

    if models_loaded:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("PCA — Explained Variance")
            if (ASSETS_DIR / "scree_plot.png").exists():
                st.image(str(ASSETS_DIR / "scree_plot.png"), use_container_width=True)
            evs = metrics["pca_explained_variance"]
            for i, ev in enumerate(evs):
                st.metric(f"PC{i+1}", f"{ev*100:.1f}%")
            st.metric("Cumulative", f"{metrics['pca_cumulative']*100:.1f}%")

        with c2:
            st.subheader("Ridge Regression")
            st.metric("Best alpha (RidgeCV)", metrics["ridge"]["best_alpha"])
            st.metric("Test R²", metrics["ridge"]["r2_test"])
            st.metric("Cross-val R²", metrics["ridge"]["r2_cv"])
            st.metric("MAE", f"{metrics['ridge']['mae']:.2f}")

        st.subheader("PCA Cluster Scatter")
        if (ASSETS_DIR / "pca_clusters.png").exists():
            st.image(str(ASSETS_DIR / "pca_clusters.png"), use_container_width=True)
    else:
        st.warning("Train models first: `python src/train.py`")
