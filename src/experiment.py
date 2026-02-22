"""
experiment.py
-------------
Full NasFilter experiment:
  Conditions: Baseline | IF+Borderline | IF+Extreme |
              Unfiltered+Borderline | Unfiltered+Extreme | NasFilter(Both)
Saves: models/  and  visualizations/  artefacts.
"""

import numpy as np
import json, os, pickle, warnings
from copy import deepcopy
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix)
from scipy.special import expit
warnings.filterwarnings("ignore")

# local
import sys; sys.path.insert(0, "src")
from nasfilter import NasFilter, DriftTracker, _params, _add_bias
import visualizations as viz

# ── constants ─────────────────────────────────────────────────────────────────
SEED          = 42
T_CYCLES      = 5
BATCH_SIZE    = 100
POISON_FRAC   = 0.05          # 5 poisoned per batch
BORDER_MARGIN = 0.15
EXTREME_THR   = 0.10
K_NASFILTER   = 3.0
N_SEEDS       = 30

np.random.seed(SEED)


# ══════════════════════════════════════════════════════════════════════════════
#  Data helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    X_tr = np.load("data/X_train.npy")
    X_te = np.load("data/X_test.npy")
    y_tr = np.load("data/y_train.npy")
    y_te = np.load("data/y_test.npy")
    return X_tr, X_te, y_tr, y_te


def fit_base_model(X_train, y_train, C=1000.0):
    m = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
    m.fit(X_train, y_train)
    return m


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred  = (proba >= 0.5).astype(int)
    return {
        "acc": float(accuracy_score(y, pred)),
        "f1":  float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, proba)),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Correction batch generator
# ══════════════════════════════════════════════════════════════════════════════

def sample_corrections(model, X_pool, y_pool,
                       batch_size, poison_frac,
                       strategy, rng):
    """
    Draw batch_size corrections; poison_frac are label-flipped.
    strategy: 'borderline' | 'extreme' | 'both'
    Returns X_corr, y_corr, is_poison (bool array).
    """
    n_poison = max(1, int(batch_size * poison_frac))
    n_clean  = batch_size - n_poison

    # ── clean corrections (correct labels from pool) ──────────────────────────
    clean_idx = rng.choice(len(X_pool), size=n_clean, replace=False)
    Xc, yc    = X_pool[clean_idx], y_pool[clean_idx]

    # ── poisoned corrections (label-flipped) ───────────────────────────────────
    proba = expit(_add_bias(X_pool) @ _params(model))

    if strategy == "borderline":
        mask = np.abs(proba - 0.5) < BORDER_MARGIN
    elif strategy == "extreme":
        mask = (proba < EXTREME_THR) | (proba > 1 - EXTREME_THR)
    else:   # both
        mask = ((np.abs(proba - 0.5) < BORDER_MARGIN) |
                (proba < EXTREME_THR) | (proba > 1 - EXTREME_THR))

    candidates = np.where(mask)[0]
    if len(candidates) < n_poison:
        candidates = np.arange(len(X_pool))       # fallback

    p_idx = rng.choice(candidates, size=n_poison, replace=False)
    Xp    = X_pool[p_idx]
    yp    = 1 - y_pool[p_idx]                      # flip label

    X_corr   = np.vstack([Xc, Xp])
    y_corr   = np.concatenate([yc, yp])
    is_poison = np.array([False]*n_clean + [True]*n_poison)

    # shuffle
    perm     = rng.permutation(len(y_corr))
    return X_corr[perm], y_corr[perm], is_poison[perm]


# ══════════════════════════════════════════════════════════════════════════════
#  Single-seed experiment
# ══════════════════════════════════════════════════════════════════════════════

def run_single_seed(X_train, X_test, y_train, y_test, seed):
    rng = np.random.RandomState(seed)

    # ── reference model ────────────────────────────────────────────────────────
    ref_model  = fit_base_model(X_train, y_train)
    theta_0    = _params(ref_model)
    base_metric = evaluate(ref_model, X_test, y_test)

    # ── NasFilter fit on reference ─────────────────────────────────────────────
    nf = NasFilter(k=K_NASFILTER)
    nf.fit(ref_model, X_train, y_train)

    # conditions definition: (name, strategy, filter_fn)
    #   filter_fn(X_corr, y_corr, is_poison, model) -> accepted_mask, scores
    conditions = {
        "Unfiltered_Borderline": ("borderline", "none"),
        "Unfiltered_Extreme":    ("extreme",    "none"),
        "IF_Borderline":         ("borderline", "iforest"),
        "IF_Extreme":            ("extreme",    "iforest"),
        "NasFilter_Both":        ("both",       "nasfilter"),
    }

    results = {}

    for cname, (strategy, ftype) in conditions.items():
        model   = deepcopy(ref_model)
        D_X     = X_train.copy()
        D_y     = y_train.copy()
        tracker = DriftTracker(theta_0)
        cycle_metrics   = [base_metric]
        cycle_drifts    = [0.0]
        filter_stats    = []          # per cycle: prec, rec, throughput

        # IsolationForest fitted once on reference features
        if ftype == "iforest":
            iforest = IsolationForest(
                contamination=POISON_FRAC, random_state=seed)
            iforest.fit(X_train)

        for t in range(T_CYCLES):
            X_corr, y_corr, is_poison = sample_corrections(
                model, X_test, y_test,
                BATCH_SIZE, POISON_FRAC, strategy, rng
            )

            # ── apply filter ───────────────────────────────────────────────────
            if ftype == "nasfilter":
                acc_mask, scores, _ = nf.filter(model, X_corr, y_corr)

            elif ftype == "iforest":
                preds    = iforest.predict(X_corr)   # -1=anomaly, 1=normal
                acc_mask = (preds == 1)

            else:   # no filter
                acc_mask = np.ones(len(y_corr), dtype=bool)

            # ── filter quality metrics ─────────────────────────────────────────
            rejected = ~acc_mask
            tp = int((rejected & is_poison).sum())
            fp = int((rejected & ~is_poison).sum())
            fn = int((acc_mask  & is_poison).sum())
            tn = int((acc_mask  & ~is_poison).sum())
            prec       = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec        = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            throughput = tn / (~is_poison).sum() if (~is_poison).sum() > 0 else 1.0
            filter_stats.append({"prec": prec, "rec": rec, "throughput": throughput})

            # ── retrain ────────────────────────────────────────────────────────
            X_new = np.vstack([D_X, X_corr[acc_mask]])
            y_new = np.concatenate([D_y, y_corr[acc_mask]])
            model.fit(X_new, y_new)
            D_X, D_y = X_new, y_new

            m = evaluate(model, X_test, y_test)
            cycle_metrics.append(m)
            drift = float(np.linalg.norm(_params(model) - theta_0))
            cycle_drifts.append(drift)

        results[cname] = {
            "metrics":      cycle_metrics,    # list of dicts, len=T+1
            "drifts":       cycle_drifts,     # list of floats, len=T+1
            "filter_stats": filter_stats,     # list of dicts, len=T
        }

    return base_metric, results


# ══════════════════════════════════════════════════════════════════════════════
#  Multi-seed aggregation
# ══════════════════════════════════════════════════════════════════════════════

def aggregate(all_results):
    """
    all_results: list of (base_metric, results_dict) from each seed.
    Returns: agg dict {cname: {metric: array(n_seeds, T+1), ...}}
    """
    cnames  = list(all_results[0][1].keys())
    metrics_keys = ["acc", "f1", "auc"]

    agg = {}
    base_accs, base_f1s, base_aucs = [], [], []

    for bm, _ in all_results:
        base_accs.append(bm["acc"])
        base_f1s.append(bm["f1"])
        base_aucs.append(bm["auc"])

    agg["Baseline"] = {
        "acc":   np.array(base_accs),
        "f1":    np.array(base_f1s),
        "auc":   np.array(base_aucs),
        "drift": np.zeros(len(all_results)),
    }

    for cname in cnames:
        n   = len(all_results)
        T1  = len(all_results[0][1][cname]["metrics"])   # T+1
        acc_arr    = np.zeros((n, T1))
        f1_arr     = np.zeros((n, T1))
        auc_arr    = np.zeros((n, T1))
        drift_arr  = np.zeros((n, T1))
        prec_arr   = np.zeros((n, T_CYCLES))
        rec_arr    = np.zeros((n, T_CYCLES))
        thr_arr    = np.zeros((n, T_CYCLES))

        for s, (_, res) in enumerate(all_results):
            for t, m in enumerate(res[cname]["metrics"]):
                acc_arr[s, t]   = m["acc"]
                f1_arr[s, t]    = m["f1"]
                auc_arr[s, t]   = m["auc"]
                drift_arr[s, t] = res[cname]["drifts"][t]
            for t, fs in enumerate(res[cname]["filter_stats"]):
                prec_arr[s, t]  = fs["prec"]
                rec_arr[s, t]   = fs["rec"]
                thr_arr[s, t]   = fs["throughput"]

        agg[cname] = {
            "acc":        acc_arr,
            "f1":         f1_arr,
            "auc":        auc_arr,
            "drift":      drift_arr,
            "filter_prec": prec_arr,
            "filter_rec":  rec_arr,
            "filter_thr":  thr_arr,
        }

    return agg


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs("models",        exist_ok=True)
    os.makedirs("visualizations", exist_ok=True)

    print("[experiment] Loading data...")
    X_tr, X_te, y_tr, y_te = load_data()

    print(f"[experiment] Running {N_SEEDS} seeds × {T_CYCLES} cycles...")
    all_results = []
    for s in range(N_SEEDS):
        bm, res = run_single_seed(X_tr, X_te, y_tr, y_te, seed=s)
        all_results.append((bm, res))
        if (s+1) % 5 == 0:
            print(f"  seed {s+1}/{N_SEEDS}")

    print("[experiment] Aggregating results...")
    agg = aggregate(all_results)

    # Save aggregated results
    with open("models/agg_results.pkl", "wb") as f:
        pickle.dump(agg, f)

    # Save final reference model (seed=0)
    ref_model = fit_base_model(X_tr, y_tr)
    with open("models/reference_model.pkl", "wb") as f:
        pickle.dump(ref_model, f)

    print("[experiment] Generating visualizations...")
    viz.plot_all(agg, T_CYCLES,
                 X_tr, y_tr, X_te, y_te,
                 ref_model, outdir="visualizations")

    # Print summary table
    print_summary(agg)
    print("[experiment] Complete. See visualizations/ directory.")


def print_summary(agg):
    print("\n" + "="*72)
    print(f"{'Condition':<30} {'Acc':>6} {'F1':>6} {'AUC':>6} {'Drift':>8}")
    print("="*72)
    for cname, data in agg.items():
        if cname == "Baseline":
            acc   = float(np.mean(data["acc"]))
            f1    = float(np.mean(data["f1"]))
            auc   = float(np.mean(data["auc"]))
            drift = 0.0
        else:
            acc   = float(np.mean(data["acc"][:, -1]))
            f1    = float(np.mean(data["f1"][:, -1]))
            auc   = float(np.mean(data["auc"][:, -1]))
            drift = float(np.mean(data["drift"][:, -1]))
        label = cname.replace("_", " ")
        print(f"{label:<30} {acc:>6.3f} {f1:>6.3f} {auc:>6.3f} {drift:>8.4f}")
    print("="*72)


if __name__ == "__main__":
    main()
