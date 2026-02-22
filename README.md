# NasFilter: Robust Human-in-the-Loop Learning Against Gradual Feedback Poisoning

> **Paper:** *NasFilter: Robust Human-in-the-Loop Learning Against Gradual Feedback Poisoning via Projected Influence Filtering*
> **Author:** Nasiru Iliya — Independent Researcher

---

## Overview

NasFilter is a pre-retraining defence mechanism for Human-in-the-Loop (HITL) machine learning systems. It detects and filters malicious or biased human corrections *before* they are incorporated into model retraining, using **projected influence functions** rather than statistical anomaly detection.

The core insight is that poisoned corrections may be statistically indistinguishable from legitimate ones in input space, while being functionally harmful in parameter space. NasFilter operates in **parameter effect space** by computing each correction's projected influence on the majority data distribution and gating acceptance against a distributional boundary established from a trusted reference dataset.

```
Vanilla Data → Train → Deploy → HITL Operator → [NasFilter] → Retrain
                                                      ↑
                                          Filters by projected influence
                                          before corrections enter training
```

---

## Project Structure

```
nasfilter/
│
├── run_experiment.py          # One-command pipeline — start here
├── app.py                     # Flask HITL interface
├── requirements.txt
│
├── src/
│   ├── data_prep.py           # Preprocessing, encoding, train/test split
│   ├── nasfilter.py           # Core: Hessian, influence functions, NasFilter class
│   ├── experiment.py          # Full experiment: 6 conditions × 30 seeds × 5 cycles
│   └── visualizations.py     # All 8 paper figures
│
├── data/                      # Auto-created on first run
│   ├── german_credit.csv
│   ├── X_train.npy / X_test.npy
│   ├── y_train.npy / y_test.npy
│   ├── feature_names.json
│   └── col_info.json
│
├── models/                    # Auto-created on first run
│   ├── reference_model.pkl    # Trained reference logistic regression
│   └── agg_results.pkl        # Aggregated results (30 seeds)
│
├── visualizations/            # All figures saved here (300 dpi)
│   ├── 01_performance_curves.png
│   ├── 02_parameter_drift.png
│   ├── 03_decision_boundary.png
│   ├── 04_filter_metrics.png
│   ├── 05_influence_distribution.png
│   ├── 06_final_comparison_bar.png
│   ├── 07_confusion_matrices.png
│   └── 08_drift_bound.png
│
└── hitl_records/              # Auto-created on first run
    └── hitl_corrections.csv   # Cumulative HITL correction log
```

---

## Installation

**Requires Python 3.9+**

```bash
# Clone or unzip the project
cd nasfilter

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Quickstart

### 1 — Run the Full Experiment

```bash
python run_experiment.py
```

This executes the complete pipeline in one command:

1. Generates and preprocesses the German Credit dataset (1,000 instances)
2. Runs 6 experimental conditions × 30 random seeds × 5 retraining cycles
3. Aggregates results with 95% confidence intervals
4. Saves all 8 figures to `visualizations/`
5. Prints the final-cycle summary table to console

Expected runtime: ~2–4 minutes on a standard laptop.

### 2 — Launch the HITL Interface

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

The interface allows a loan officer to:
- Enter applicant attributes via form controls
- View the model's prediction and class probabilities
- Confirm or correct the predicted label
- Save corrections (appended cumulatively to `hitl_records/hitl_corrections.csv`)
- View the last 10 corrections with agreement/disagreement tracking

---

## Experimental Design

### Dataset

UCI German Credit dataset — 1,000 loan applicants, 9 features (demographic, financial, loan-related), binary label: Good / Bad credit risk (~61% Good, ~39% Bad).

### Conditions

| Condition | Strategy | Filter |
|---|---|---|
| Baseline (Clean) | None | None |
| Unfiltered + Borderline | Borderline label flip | None |
| Unfiltered + Extreme | Extreme label flip | None |
| Isolation Forest + Borderline | Borderline label flip | iForest |
| Isolation Forest + Extreme | Extreme label flip | iForest |
| **NasFilter (Both)** | Borderline + Extreme | **NasFilter** |

### Protocol

- **Base model:** L2-regularised logistic regression (C = 1000)
- **Retraining cycles:** T = 5
- **Corrections per cycle:** 100 instances (5% poisoned = 5 per cycle)
- **Borderline poisoning:** instances where |p − 0.5| < 0.15
- **Extreme poisoning:** instances where p < 0.10 or p > 0.90
- **NasFilter sensitivity:** k = 3.0 (μ₀ ± 3σ₀ acceptance band)
- **Repetitions:** 30 random seeds; means and 95% CI reported
- **Metrics:** Accuracy, macro F1-score, AUC-ROC, L2 parameter drift, filter precision/recall/throughput

---

## Visualizations

All figures are saved to `visualizations/` at 300 dpi.

| File | Description |
|---|---|
| `01_performance_curves.png` | F1, Accuracy, AUC across all 5 retraining cycles per condition, with 95% CI bands |
| `02_parameter_drift.png` | Cumulative L2 parameter drift ‖θₜ − θ₀‖₂ across cycles |
| `03_decision_boundary.png` | 2-D PCA projection of decision boundary: Baseline / Poisoned / NasFilter (3-panel) |
| `04_filter_metrics.png` | Filter precision, recall, and legitimate correction throughput per cycle |
| `05_influence_distribution.png` | Projected influence score histograms: reference P₀, clean corrections, poisoned corrections, with acceptance band |
| `06_final_comparison_bar.png` | Final-cycle grouped bar chart (F1, Acc, AUC) with 95% CI for all conditions |
| `07_confusion_matrices.png` | Side-by-side confusion matrices: Baseline, Poisoned, NasFilter |
| `08_drift_bound.png` | Empirical drift vs theoretical bound from Theorem 1 at multiple τ values |

---

## Core API

### `NasFilter` class (`src/nasfilter.py`)

```python
from src.nasfilter import NasFilter

# Initialise with sensitivity hyperparameter k
nf = NasFilter(k=3.0)

# Establish reference distribution from clean dataset
nf.fit(reference_model, X_train, y_train)

# Filter a correction batch before retraining
accepted_mask, scores, info = nf.filter(model, X_corrections, y_corrections)

# accepted_mask : bool array (m,) — True = accept
# scores        : float array (m,) — projected influence score per correction
# info          : dict with n_accepted, n_rejected, lb, ub, mu, std
```

### Key mathematical operations

**Projected influence score** (Eq. 6 in the paper):

```
I(zᵢ) = −∇_θ ℓ(zᵢ)ᵀ H⁻¹ ∇_θ L_maj
```

**Filtering decision rule:**

```
accept if  μ₀ − k·σ₀  ≤  I(zᵢ)  ≤  μ₀ + k·σ₀
reject otherwise
```

**Drift bound (Theorem 1):**

```
‖θ_T − θ₀‖  ≤  T · m · τ / λ_min
```

---

## HITL Correction Log Format

Each correction saved via the Flask interface appends one row to `hitl_records/hitl_corrections.csv`:

| Column | Description |
|---|---|
| `timestamp` | UTC ISO 8601 timestamp |
| `model_prediction` | Model's original prediction (Good / Bad) |
| `hitl_correction` | Operator's confirmed or corrected label |
| `Age`, `Sex`, `Job`, … | All 9 applicant input features |

Rows where `model_prediction ≠ hitl_correction` represent genuine corrections that can be fed into subsequent NasFilter-filtered retraining cycles.

---

## Running Components Individually

```bash
# Data preparation only
python src/data_prep.py

# Experiment only (requires data/ to exist)
python src/experiment.py

# HITL Flask interface
python app.py
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `scikit-learn` | Logistic regression, Isolation Forest, metrics, PCA |
| `numpy` | Hessian, influence computation, array operations |
| `scipy` | Sigmoid (expit), Wilcoxon test |
| `pandas` | Dataset loading, HITL CSV management |
| `matplotlib` | All visualizations |
| `seaborn` | Plot styling |
| `flask` | HITL web interface |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{iliya2025nasfilter,
  title     = {NasFilter: Robust Human-in-the-Loop Learning Against
               Gradual Feedback Poisoning via Projected Influence Filtering},
  author    = {Iliya, Nasiru},
  year      = {2025}
}
```

---

## License

MIT License. See `LICENSE` for details.
