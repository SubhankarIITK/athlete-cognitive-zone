"""
generate_data.py
────────────────
Generates a synthetic athlete dataset that merges:
  • Cognitive fatigue proxies (neurofeedback-inspired signals)
  • Sports performance metrics (reaction time, accuracy, endurance)

Grounded in sports science literature on cognitive load and performance:
  - Theta/Alpha EEG band ratios increase with mental fatigue
  - Reaction time degrades with cognitive load
  - Heart rate variability (HRV) drops under fatigue
  - RPE (Borg scale) correlates with both physical & mental fatigue

Athlete performance zones (inspired by NeuralPort's ZONE-Z concept):
  Zone A — PEAK     : minimal fatigue, maximal performance
  Zone B — OPTIMAL  : mild fatigue, sustained performance
  Zone C — DECLINE  : moderate fatigue, performance dipping
  Zone D — CRITICAL : high fatigue, performance severely impaired
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_ATHLETES = 500
OUTPUT_DIR = Path(__file__).parent.parent / "data"

SPORTS = ["Basketball", "Football", "Tennis", "Swimming", "Cycling",
          "Sprinting", "Rowing", "Martial Arts"]

ZONE_PROFILES = {
    "A_PEAK": dict(
        # Cognitive fatigue signals — LOW fatigue
        theta_alpha_ratio=(0.5, 0.8),      # EEG band ratio (high = more fatigued)
        hrv_rmssd_ms=(55, 80),             # Heart rate variability — high = fresh
        cognitive_load_score=(10, 30),     # 0-100 composite, low = alert
        reaction_time_ms=(190, 240),       # Lower = faster = better
        sustained_attention_score=(80, 95),# 0-100, high = good
        dual_task_accuracy_pct=(82, 95),   # % accuracy under dual task
        mental_fatigue_borg=(6, 10),       # Borg CR10 mental fatigue (0-20)
        # Performance metrics — HIGH performance
        performance_score=(82, 95),        # 0-100 overall performance
        decision_accuracy_pct=(84, 96),    # % correct tactical decisions
        physical_output_pct=(88, 98),      # % of max physical output
        error_rate_pct=(2, 8),             # % errors in task execution
    ),
    "B_OPTIMAL": dict(
        theta_alpha_ratio=(0.8, 1.2),
        hrv_rmssd_ms=(40, 55),
        cognitive_load_score=(30, 52),
        reaction_time_ms=(240, 290),
        sustained_attention_score=(65, 80),
        dual_task_accuracy_pct=(68, 82),
        mental_fatigue_borg=(10, 13),
        performance_score=(65, 82),
        decision_accuracy_pct=(68, 84),
        physical_output_pct=(72, 88),
        error_rate_pct=(8, 18),
    ),
    "C_DECLINE": dict(
        theta_alpha_ratio=(1.2, 1.8),
        hrv_rmssd_ms=(28, 40),
        cognitive_load_score=(52, 72),
        reaction_time_ms=(290, 360),
        sustained_attention_score=(45, 65),
        dual_task_accuracy_pct=(50, 68),
        mental_fatigue_borg=(13, 16),
        performance_score=(45, 65),
        decision_accuracy_pct=(48, 68),
        physical_output_pct=(52, 72),
        error_rate_pct=(18, 32),
    ),
    "D_CRITICAL": dict(
        theta_alpha_ratio=(1.8, 2.8),
        hrv_rmssd_ms=(15, 28),
        cognitive_load_score=(72, 95),
        reaction_time_ms=(360, 500),
        sustained_attention_score=(20, 45),
        dual_task_accuracy_pct=(30, 50),
        mental_fatigue_borg=(16, 20),
        performance_score=(20, 45),
        decision_accuracy_pct=(25, 48),
        physical_output_pct=(28, 52),
        error_rate_pct=(32, 60),
    ),
}

ZONE_LABEL_MAP = {"A_PEAK": 0, "B_OPTIMAL": 1, "C_DECLINE": 2, "D_CRITICAL": 3}
ZONE_COLORS = {"A_PEAK": "#1D9E75", "B_OPTIMAL": "#EF9F27",
               "C_DECLINE": "#E86C3A", "D_CRITICAL": "#E24B4A"}


def generate_athletes(n: int = N_ATHLETES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_per_zone = n // 4
    records = []

    for zone_name, profile in ZONE_PROFILES.items():
        sport_choices = rng.choice(SPORTS, n_per_zone)
        age_choices = rng.integers(18, 38, n_per_zone)
        exp_choices = rng.integers(1, 20, n_per_zone)

        for i in range(n_per_zone):
            row = {
                "athlete_id": f"ATH_{len(records):04d}",
                "sport": sport_choices[i],
                "age": int(age_choices[i]),
                "experience_years": int(exp_choices[i]),
                "performance_zone": zone_name,
                "zone_label": ZONE_LABEL_MAP[zone_name],
            }
            for feat, (lo, hi) in profile.items():
                base = rng.uniform(lo, hi)
                jitter = rng.normal(0, (hi - lo) * 0.07)
                row[feat] = round(float(np.clip(base + jitter, lo * 0.75, hi * 1.25)), 3)
            records.append(row)

    df = pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)

    # ── Derived composite features ─────────────────────────────────────────
    # Cognitive Recovery Index: HRV + sustained attention - theta/alpha ratio
    df["cognitive_recovery_index"] = (
        (df["hrv_rmssd_ms"] / 80) * 0.4 +
        (df["sustained_attention_score"] / 100) * 0.4 -
        (df["theta_alpha_ratio"] / 2.8) * 0.2
    ).clip(0, 1).round(4)

    # Performance Efficiency Ratio: output vs fatigue cost
    df["performance_efficiency"] = (
        df["performance_score"] / (df["cognitive_load_score"] + 1)
    ).round(4)

    # Neuro-Motor Index: links cognitive and physical signals
    df["neuro_motor_index"] = (
        (1 - df["reaction_time_ms"] / 500) * 0.5 +
        (df["dual_task_accuracy_pct"] / 100) * 0.5
    ).clip(0, 1).round(4)

    return df


def save_data(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "athlete_cognitive_performance.csv"
    df.to_csv(path, index=False)
    print(f"✓ Saved {len(df)} athlete sessions → {path}")
    print("\nZone distribution:")
    print(df["performance_zone"].value_counts().to_string())


if __name__ == "__main__":
    df = generate_athletes()
    save_data(df)
    print(f"\nDataset shape: {df.shape}")
    print(df.head(3).to_string())
