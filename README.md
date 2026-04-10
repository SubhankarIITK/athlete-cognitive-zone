# ⚡ Athlete Cognitive Zone System
### Multivariate Analysis of Cognitive Fatigue → Sports Performance

> Inspired by **NeuralPort's ZONE-Z** — a Neurofeedback-based system that scientifically recreates the "ZONE" of peak focus and alertness in athletes.

---

## Overview

This project applies **PCA, K-Means clustering, and Ridge regression** to model the relationship between **cognitive fatigue signals** and **sports performance outcomes** across 500 simulated athlete sessions.

The core hypothesis — grounded in neuroscience and sports science — is that **brain fatigue measurably degrades athletic performance** through specific, quantifiable neurofeedback signals. By identifying an athlete's current **cognitive zone**, coaches and performance staff can make data-driven decisions about training load, rest, and competition readiness.

---

## Performance Zones (ZONE-Z inspired)

| Zone | State | EEG Theta/Alpha | HRV | Performance |
|------|-------|-----------------|-----|-------------|
| 🟢 **A — PEAK** | Maximum alertness | 0.5–0.8 | 55–80 ms | 82–95 |
| 🟡 **B — OPTIMAL** | Sustained performance | 0.8–1.2 | 40–55 ms | 65–82 |
| 🟠 **C — DECLINE** | Cognitive fatigue onset | 1.2–1.8 | 28–40 ms | 45–65 |
| 🔴 **D — CRITICAL** | Severe fatigue, impairment | 1.8–2.8 | 15–28 ms | 20–45 |

---

## Cognitive Fatigue Signals

| Feature | Description | Direction |
|---------|-------------|-----------|
| `theta_alpha_ratio` | EEG band ratio — validated mental fatigue marker | ↑ worse |
| `hrv_rmssd_ms` | Heart rate variability — autonomic recovery indicator | ↓ worse |
| `cognitive_load_score` | Composite load index (0–100) | ↑ worse |
| `reaction_time_ms` | Simple reaction latency (ms) | ↑ worse |
| `sustained_attention_score` | Vigilance task performance (0–100) | ↓ worse |
| `dual_task_accuracy_pct` | Accuracy under cognitive dual load (%) | ↓ worse |
| `mental_fatigue_borg` | Borg CR10 perceived mental fatigue | ↑ worse |
| `cognitive_recovery_index` | Derived: HRV + attention − theta composite | ↓ worse |
| `neuro_motor_index` | Derived: cognitive-motor coupling score | ↓ worse |

---

## ML Pipeline

### 1. PCA — Cognitive Dimensionality Reduction
Principal Component Analysis extracts **latent fatigue dimensions** from the 9-feature cognitive signal space. PC1 captures overall cognitive alertness; PC2 captures neuro-motor coupling. 4 components explain >90% of variance.

### 2. K-Means Clustering — Unsupervised Zone Discovery
K-Means (k=4) applied to the PCA-reduced space discovers performance zones **without using labels** — validating that the fatigue signals themselves naturally separate into four distinct cognitive states.

### 3. Ridge Regression — Performance Score Prediction
Ridge regression (alpha tuned via 5-fold RidgeCV) predicts an athlete's **performance score** from their cognitive fatigue signals. Regularisation prevents overfitting on correlated biometric features.

**Regularisation choices:**
- IQR-based outlier clipping before scaling
- StandardScaler normalisation
- L2 regularisation via Ridge (controls multicollinearity between correlated fatigue signals)
- 5-fold cross-validation for alpha selection and R² estimation

---

## Project Structure

```
athlete-cognitive-zone/
├── app.py                          # 5-page Streamlit dashboard
├── src/
│   ├── generate_data.py            # Synthetic athlete dataset (500 sessions)
│   ├── features.py                 # Feature engineering, PCA, K-Means, scaling
│   └── train.py                    # Full training pipeline + all visualisations
├── notebooks/
│   └── eda_analysis.ipynb          # EDA, correlation analysis, elbow method
├── data/                           # Generated CSV (after pipeline run)
├── models/                         # scaler, pca, kmeans, ridge .pkl + metrics.json
├── assets/                         # pca_clusters, scree, zone_radar, regression plots
├── requirements.txt
└── Makefile
```

---

## Quick Start

```bash
git clone https://github.com/<your-username>/athlete-cognitive-zone.git
cd athlete-cognitive-zone
pip install -r requirements.txt

# One command: generate data → train → launch dashboard
make run

# Or step by step:
make data        # 500 athlete sessions
make train       # PCA + K-Means + Ridge + all plots
streamlit run app.py
```

---

## Dashboard Pages

| Page | Content |
|------|---------|
| **Athlete Profiler** | Input neurofeedback signals → zone prediction + radar chart + coach recommendation |
| **Zone Explorer** | PCA scatter, feature violin plots by zone |
| **Performance Impact** | Fatigue → performance curves, regression results, zone radar |
| **Cohort Analysis** | Zone distribution by sport, experience vs performance |
| **Model Insights** | PCA scree, explained variance, Ridge coefficients |

---

## Key Results

- Theta/alpha EEG ratio and HRV emerge as the **strongest predictors** of performance zone
- K-Means clusters align strongly with the ground-truth zones — validating the signal quality
- Ridge R² > 0.97 on held-out test set for performance score prediction
- PERCLOS analogue (cognitive load composite) tracks closely with error rate

---

## Scientific Background

- **Theta/Alpha ratio**: Validated EEG marker of mental fatigue (Holm et al., 2009; Klimesch, 1999)
- **HRV as fatigue indicator**: Autonomic nervous system recovery proxy (Task Force, 1996)
- **Cognitive load → performance**: Dual-task methodology for real-world cognitive assessment (Baddeley, 2003)
- **Neurofeedback and ZONE states**: NeuralPort ZONE-Z system — [neuralport.jp](https://neuralport.jp)

---

*Built to advance the mission of NeuralPort: quantifying the invisible phenomenon of brain fatigue and scientifically recreating peak performance states.*
