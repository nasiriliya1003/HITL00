"""
run_experiment.py
-----------------
One-command pipeline:
  1. Prepare data
  2. Run experiment (all conditions, 30 seeds)
  3. Generate all visualizations
  4. Print summary table

Usage (from nasfilter/ directory):
  python run_experiment.py
"""

import os, sys, subprocess, time

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
sys.path.insert(0, os.path.join(BASE, "src"))

BANNER = """
╔══════════════════════════════════════════════════════╗
║          NasFilter Experiment Pipeline               ║
║  Feedback-Induced Parameter Drift in HITL Systems    ║
╚══════════════════════════════════════════════════════╝
"""
print(BANNER)


def step(msg):
    print(f"\n{'─'*56}")
    print(f"  {msg}")
    print(f"{'─'*56}")


# ── Step 1: data prep ─────────────────────────────────────────────────────────
step("Step 1 / 3 — Data Preparation")
from src.data_prep import main as data_main
data_main()


# ── Step 2: experiment ────────────────────────────────────────────────────────
step("Step 2 / 3 — Running Experiment (30 seeds × 5 cycles)")
t0 = time.time()
from src.experiment import main as exp_main
exp_main()
print(f"\n  Experiment finished in {time.time()-t0:.1f}s")


# ── Step 3: done ──────────────────────────────────────────────────────────────
step("Step 3 / 3 — Complete")
print("""
  ✓ Artefacts:
    models/reference_model.pkl     — reference logistic regression
    models/agg_results.pkl         — aggregated results (30 seeds)

  ✓ Visualizations (visualizations/):
    01_performance_curves.png      — F1/Acc/AUC across cycles
    02_parameter_drift.png         — Cumulative L2 drift
    03_decision_boundary.png       — 2-D PCA boundary (3-panel)
    04_filter_metrics.png          — Precision / Recall / Throughput
    05_influence_distribution.png  — Reference vs correction scores
    06_final_comparison_bar.png    — Final-cycle bar chart with CI
    07_confusion_matrices.png      — Confusion matrices
    08_drift_bound.png             — Empirical vs theoretical bound

  ✓ HITL Interface:
    Run:  python app.py
    Open: http://127.0.0.1:5000
""")
