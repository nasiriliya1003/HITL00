"""
visualizations.py
-----------------
All plots for the NasFilter paper.
Every figure is saved to visualizations/ with 300 dpi.

Figures produced:
  01_performance_curves.png   — F1/Acc/AUC across cycles per condition
  02_parameter_drift.png      — Cumulative L2 drift across cycles
  03_decision_boundary.png    — 2-D PCA boundary shift (3-panel)
  04_filter_metrics.png       — Precision / Recall / Throughput per cycle
  05_influence_distribution.png — Reference vs correction score distribution
  06_final_comparison_bar.png — Final-cycle bar chart with CI
  07_confusion_matrices.png   — Confusion matrices (baseline vs poisoned vs NasFilter)
  08_drift_bound.png          — Empirical drift vs theoretical bound
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from scipy.special import expit
from copy import deepcopy
import os, sys, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, "src")
from nasfilter import NasFilter, _params, _add_bias

# ── palette & style ───────────────────────────────────────────────────────────
PALETTE = {
    "Baseline":              "#2c7bb6",
    "Unfiltered_Borderline": "#d7191c",
    "Unfiltered_Extreme":    "#f46d43",
    "IF_Borderline":         "#abdda4",
    "IF_Extreme":            "#66c2a5",
    "NasFilter_Both":        "#1a9641",
}
LABELS = {
    "Baseline":              "Baseline (Clean)",
    "Unfiltered_Borderline": "Unfiltered + Borderline",
    "Unfiltered_Extreme":    "Unfiltered + Extreme",
    "IF_Borderline":         "IsoForest + Borderline",
    "IF_Extreme":            "IsoForest + Extreme",
    "NasFilter_Both":        "NasFilter (Both)",
}
STYLE = {
    "Baseline":              dict(lw=2.0, ls="--", marker="o", ms=5),
    "Unfiltered_Borderline": dict(lw=2.0, ls="-",  marker="s", ms=5),
    "Unfiltered_Extreme":    dict(lw=2.0, ls="-",  marker="^", ms=5),
    "IF_Borderline":         dict(lw=1.5, ls=":",  marker="D", ms=4),
    "IF_Extreme":            dict(lw=1.5, ls=":",  marker="P", ms=4),
    "NasFilter_Both":        dict(lw=2.5, ls="-",  marker="*", ms=7),
}

plt.rcParams.update({
    "font.family":     "serif",
    "font.size":       11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi":      100,
})

CYCLES = np.arange(6)   # 0..5


# ══════════════════════════════════════════════════════════════════════════════
#  helpers
# ══════════════════════════════════════════════════════════════════════════════

def _mean_ci(arr):
    """Return (mean, lower_95, upper_95) across seed axis (axis=0)."""
    m   = arr.mean(axis=0)
    se  = arr.std(axis=0) / np.sqrt(arr.shape[0])
    return m, m - 1.96*se, m + 1.96*se


def _save(fig, name, outdir):
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 1 — performance curves
# ══════════════════════════════════════════════════════════════════════════════

def plot_performance_curves(agg, T, outdir):
    metrics = [("f1", "F1-Score"), ("acc", "Accuracy"), ("auc", "AUC-ROC")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)

    for ax, (mk, mlabel) in zip(axes, metrics):
        for cname, data in agg.items():
            if cname == "Baseline":
                val = float(np.mean(data[mk]))
                ax.axhline(val, color=PALETTE[cname], lw=2, ls="--",
                           label=LABELS[cname])
            else:
                m, lo, hi = _mean_ci(data[mk])
                x = np.arange(len(m))
                ax.plot(x, m, color=PALETTE[cname], label=LABELS[cname],
                        **STYLE[cname])
                ax.fill_between(x, lo, hi, alpha=0.12, color=PALETTE[cname])

        ax.set_xlabel("Retraining Cycle", fontsize=11)
        ax.set_ylabel(mlabel, fontsize=11)
        ax.set_title(mlabel, fontweight="bold")
        ax.set_xticks(range(T+1))
        ax.set_xlim(-0.2, T+0.2)

    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=10)
    fig.suptitle("Predictive Performance Across Retraining Cycles",
                 fontweight="bold", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, "01_performance_curves.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 2 — parameter drift
# ══════════════════════════════════════════════════════════════════════════════

def plot_parameter_drift(agg, T, outdir):
    fig, ax = plt.subplots(figsize=(7, 4))

    for cname, data in agg.items():
        if cname == "Baseline":
            ax.axhline(0, color=PALETTE[cname], lw=2, ls="--",
                       label=LABELS[cname])
        else:
            m, lo, hi = _mean_ci(data["drift"])
            x = np.arange(len(m))
            ax.plot(x, m, color=PALETTE[cname], label=LABELS[cname],
                    **STYLE[cname])
            ax.fill_between(x, lo, hi, alpha=0.12, color=PALETTE[cname])

    ax.set_xlabel("Retraining Cycle")
    ax.set_ylabel(r"$\|\theta_t - \theta_0\|_2$  (L2 Parameter Drift)")
    ax.set_title("Cumulative Parameter Drift Across Retraining Cycles",
                 fontweight="bold")
    ax.set_xticks(range(T+1))
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    fig.tight_layout()
    _save(fig, "02_parameter_drift.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 3 — 2-D PCA decision boundary (3-panel)
# ══════════════════════════════════════════════════════════════════════════════

def plot_decision_boundary(X_train, y_train, X_test, y_test,
                           ref_model, outdir):
    """
    Train three versions: baseline, unfiltered-borderline, nasfilter.
    Project to 2-D PCA; draw decision boundary as filled contour.
    """
    from sklearn.linear_model import LogisticRegression
    from nasfilter import NasFilter, _params
    from scipy.special import expit

    SEED = 42
    rng  = np.random.RandomState(SEED)

    pca  = PCA(n_components=2, random_state=SEED)
    pca.fit(np.vstack([X_train, X_test]))
    Xtr2 = pca.transform(X_train)
    Xte2 = pca.transform(X_test)

    # ── helpers ────────────────────────────────────────────────────────────────
    def poison_batch(model, X_pool, y_pool, n_poison=25, strategy="borderline"):
        from nasfilter import _add_bias
        proba = expit(_add_bias(X_pool) @ _params(model))
        if strategy == "borderline":
            mask = np.abs(proba - 0.5) < 0.15
        else:
            mask = (proba < 0.1) | (proba > 0.9)
        cands = np.where(mask)[0]
        if len(cands) < n_poison:
            cands = np.arange(len(X_pool))
        idx = rng.choice(cands, size=n_poison, replace=False)
        return X_pool[idx], 1 - y_pool[idx]

    def retrain(X_tr, y_tr, X_poison, y_poison):
        m = LogisticRegression(C=1000, max_iter=1000, random_state=SEED)
        m.fit(np.vstack([X_tr, X_poison]),
              np.concatenate([y_tr, y_poison]))
        return m

    # baseline model already trained
    baseline_model = deepcopy(ref_model)

    # unfiltered borderline
    Xp, yp = poison_batch(baseline_model, X_test, y_test, strategy="borderline")
    poisoned_model = retrain(X_train, y_train, Xp, yp)

    # NasFilter
    nf = NasFilter(k=3.0)
    nf.fit(ref_model, X_train, y_train)
    from nasfilter import _add_bias as ab
    X_pool, y_pool = X_test, y_test
    acc_mask, _, _ = nf.filter(ref_model, Xp, yp)
    Xp_filt = Xp[acc_mask]
    yp_filt = yp[acc_mask]
    filtered_model = retrain(X_train, y_train,
                              Xp_filt if len(Xp_filt) > 0 else Xp[:0],
                              yp_filt if len(yp_filt) > 0 else yp[:0])

    # ── plotting ───────────────────────────────────────────────────────────────
    models   = [baseline_model, poisoned_model, filtered_model]
    titles   = ["Baseline\n(Clean)", "Unfiltered\n(Poisoned)", "NasFilter\n(Filtered)"]
    COLOURS  = ["#2c7bb6", "#d7191c", "#1a9641"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    h_range = np.linspace(Xte2[:,0].min()-0.5, Xte2[:,0].max()+0.5, 300)
    v_range = np.linspace(Xte2[:,1].min()-0.5, Xte2[:,1].max()+0.5, 300)
    xx, yy  = np.meshgrid(h_range, v_range)
    grid_2d = np.c_[xx.ravel(), yy.ravel()]

    # We need to back-transform grid from PCA space to original for prediction
    grid_orig = pca.inverse_transform(grid_2d)

    for ax, mdl, title, col in zip(axes, models, titles, COLOURS):
        zz = mdl.predict_proba(grid_orig)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=50, cmap="RdBu_r", alpha=0.65,
                    vmin=0, vmax=1)
        ax.contour(xx, yy, zz, levels=[0.5], colors=col, linewidths=2.5)

        # scatter test points
        for lbl, marker, ec in [(0, "o", "#d7191c"), (1, "s", "#2c7bb6")]:
            idx = y_test == lbl
            ax.scatter(Xte2[idx, 0], Xte2[idx, 1],
                       c=ec, marker=marker, s=20, alpha=0.55,
                       edgecolors="none")

        ax.set_title(title, fontweight="bold", fontsize=12, color=col)
        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2" if ax == axes[0] else "")
        ax.set_xticks([]); ax.set_yticks([])

    # legend for scatter
    patches = [Patch(color="#d7191c", label="Bad Credit (y=0)"),
               Patch(color="#2c7bb6", label="Good Credit (y=1)")]
    fig.legend(handles=patches, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=10)
    fig.suptitle("Decision Boundary Shift Under Poisoning",
                 fontweight="bold", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, "03_decision_boundary.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 4 — filter metrics
# ══════════════════════════════════════════════════════════════════════════════

def plot_filter_metrics(agg, T, outdir):
    filter_conds = ["IF_Borderline", "IF_Extreme", "NasFilter_Both"]
    cycles       = np.arange(1, T+1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    titles    = ["Poison Detection Precision",
                 "Poison Detection Recall",
                 "Legitimate Correction Throughput"]
    keys      = ["filter_prec", "filter_rec", "filter_thr"]

    for ax, k, title in zip(axes, keys, titles):
        for cname in filter_conds:
            data = agg[cname]
            m, lo, hi = _mean_ci(data[k])
            ax.plot(cycles, m, color=PALETTE[cname], label=LABELS[cname],
                    **STYLE[cname])
            ax.fill_between(cycles, lo, hi, alpha=0.15, color=PALETTE[cname])
        ax.set_xlabel("Retraining Cycle")
        ax.set_ylabel(title)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_xticks(cycles)
        ax.set_ylim(-0.05, 1.1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.10), frameon=False, fontsize=10)
    fig.suptitle("Filter Quality Metrics Across Retraining Cycles",
                 fontweight="bold", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, "04_filter_metrics.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 5 — influence score distributions
# ══════════════════════════════════════════════════════════════════════════════

def plot_influence_distributions(X_train, y_train, X_test, y_test,
                                 ref_model, outdir):
    from nasfilter import NasFilter, projected_influence, logistic_hessian, loss_gradient
    from scipy.special import expit
    from nasfilter import _add_bias, _params

    nf = NasFilter(k=3.0)
    nf.fit(ref_model, X_train, y_train)
    ref_scores = nf.ref_scores_

    rng = np.random.RandomState(42)
    # borderline poisoned
    proba = expit(_add_bias(X_test) @ _params(ref_model))
    mask_b = np.abs(proba - 0.5) < 0.15
    cands  = np.where(mask_b)[0]
    if len(cands) < 20: cands = np.arange(len(X_test))
    idx_p  = rng.choice(cands, size=min(20, len(cands)), replace=False)
    Xp     = X_test[idx_p]
    yp     = 1 - y_test[idx_p]   # flipped

    # clean corrections
    idx_c  = rng.choice(len(X_test), size=20, replace=False)
    Xc, yc = X_test[idx_c], y_test[idx_c]

    scores_poison = nf.score(ref_model, Xp, yp)
    scores_clean  = nf.score(ref_model, Xc, yc)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(
        min(ref_scores.min(), scores_poison.min(), scores_clean.min()) - 0.01,
        max(ref_scores.max(), scores_poison.max(), scores_clean.max()) + 0.01,
        40
    )
    ax.hist(ref_scores,   bins=bins, alpha=0.55, color="#2c7bb6",
            label="Reference distribution $\\mathcal{P}_0$", density=True)
    ax.hist(scores_clean, bins=bins, alpha=0.55, color="#1a9641",
            label="Legitimate corrections", density=True)
    ax.hist(scores_poison, bins=bins, alpha=0.55, color="#d7191c",
            label="Poisoned corrections", density=True)

    lb, ub = nf.boundaries
    ax.axvline(lb, color="#555", lw=1.8, ls="--", label=f"Lower bound ($\\mu_0 - 3\\sigma_0$)")
    ax.axvline(ub, color="#555", lw=1.8, ls=":",  label=f"Upper bound ($\\mu_0 + 3\\sigma_0$)")
    ax.axvspan(lb, ub, alpha=0.07, color="#1a9641", label="Acceptance region")

    ax.set_xlabel("Projected Influence Score  $I(z_i)$")
    ax.set_ylabel("Density")
    ax.set_title("Projected Influence Score Distributions:\nReference vs Corrections",
                 fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    _save(fig, "05_influence_distribution.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 6 — final-cycle bar chart
# ══════════════════════════════════════════════════════════════════════════════

def plot_final_comparison(agg, outdir):
    cnames = list(agg.keys())
    x      = np.arange(len(cnames))
    width  = 0.26

    f1_vals, f1_errs = [], []
    ac_vals, ac_errs = [], []
    au_vals, au_errs = [], []

    for cname in cnames:
        data = agg[cname]
        if cname == "Baseline":
            f1_vals.append(np.mean(data["f1"]))
            f1_errs.append(1.96 * np.std(data["f1"]) / np.sqrt(len(data["f1"])))
            ac_vals.append(np.mean(data["acc"]))
            ac_errs.append(1.96 * np.std(data["acc"]) / np.sqrt(len(data["acc"])))
            au_vals.append(np.mean(data["auc"]))
            au_errs.append(1.96 * np.std(data["auc"]) / np.sqrt(len(data["auc"])))
        else:
            f1_vals.append(np.mean(data["f1"][:, -1]))
            f1_errs.append(1.96 * np.std(data["f1"][:, -1]) / np.sqrt(data["f1"].shape[0]))
            ac_vals.append(np.mean(data["acc"][:, -1]))
            ac_errs.append(1.96 * np.std(data["acc"][:, -1]) / np.sqrt(data["acc"].shape[0]))
            au_vals.append(np.mean(data["auc"][:, -1]))
            au_errs.append(1.96 * np.std(data["auc"][:, -1]) / np.sqrt(data["auc"].shape[0]))

    fig, ax = plt.subplots(figsize=(13, 5))
    cols   = [PALETTE[c] for c in cnames]
    x_idx  = np.arange(len(cnames))

    b1 = ax.bar(x_idx - width, f1_vals, width, yerr=f1_errs, label="F1-Score",
                color=[c+"bb" for c in cols], edgecolor=cols, lw=1.5, capsize=4)
    b2 = ax.bar(x_idx,         ac_vals, width, yerr=ac_errs, label="Accuracy",
                color=[c+"77" for c in cols], edgecolor=cols, lw=1.5, capsize=4, hatch="//")
    b3 = ax.bar(x_idx + width, au_vals, width, yerr=au_errs, label="AUC-ROC",
                color=[c+"44" for c in cols], edgecolor=cols, lw=1.5, capsize=4, hatch="xx")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([LABELS[c] for c in cnames], rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Final-Cycle Performance Comparison (Mean ± 95% CI)",
                 fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    fig.tight_layout()
    _save(fig, "06_final_comparison_bar.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 7 — confusion matrices
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrices(X_train, y_train, X_test, y_test,
                            ref_model, outdir):
    """One confusion matrix each: Baseline, Poisoned, NasFilter."""
    from nasfilter import NasFilter, _params, _add_bias
    rng = np.random.RandomState(42)

    def get_poisoned_model(strategy="borderline", use_nasfilter=False):
        from scipy.special import expit
        proba = expit(_add_bias(X_test) @ _params(ref_model))
        if strategy == "borderline":
            mask = np.abs(proba - 0.5) < 0.15
        else:
            mask = (proba < 0.1) | (proba > 0.9)
        cands = np.where(mask)[0]
        if len(cands) < 25: cands = np.arange(len(X_test))
        idx = rng.choice(cands, size=25, replace=False)
        Xp  = X_test[idx]
        yp  = 1 - y_test[idx]

        if use_nasfilter:
            nf = NasFilter(k=3.0)
            nf.fit(ref_model, X_train, y_train)
            acc_mask, _, _ = nf.filter(ref_model, Xp, yp)
            Xp = Xp[acc_mask]; yp = yp[acc_mask]

        m = LogisticRegression(C=1000, max_iter=1000, random_state=42)
        Xt = np.vstack([X_train, Xp]) if len(Xp) > 0 else X_train
        yt = np.concatenate([y_train, yp]) if len(yp) > 0 else y_train
        m.fit(Xt, yt)
        return m

    models = [
        (ref_model,                            "Baseline\n(Clean)"),
        (get_poisoned_model("borderline"),     "Unfiltered\n(Poisoned)"),
        (get_poisoned_model("borderline",True),"NasFilter\n(Filtered)"),
    ]
    cols = ["#2c7bb6", "#d7191c", "#1a9641"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (mdl, title), col in zip(axes, models, cols):
        pred = mdl.predict(X_test)
        cm   = confusion_matrix(y_test, pred)
        im   = ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]),
                        ha="center", va="center",
                        fontsize=16, fontweight="bold",
                        color="white" if cm[i,j] > cm.max()/2 else "black")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["Pred Bad","Pred Good"], fontsize=9)
        ax.set_yticklabels(["True Bad","True Good"], fontsize=9)
        ax.set_title(title, fontweight="bold", color=col, fontsize=11)

    fig.suptitle("Confusion Matrices: Baseline vs Poisoned vs NasFilter",
                 fontweight="bold", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, "07_confusion_matrices.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Figure 8 — empirical drift vs theoretical bound
# ══════════════════════════════════════════════════════════════════════════════

def plot_drift_bound(agg, T, X_train, y_train, ref_model, outdir):
    from nasfilter import logistic_hessian

    H     = logistic_hessian(ref_model, X_train)
    evals = np.linalg.eigvalsh(H)
    lam_min = float(evals.min())

    m        = 5         # poisoned per cycle (5% of 100)
    tau_vals = np.linspace(0.001, 0.05, 200)
    cycles_t = np.arange(T+1)

    # empirical NasFilter drift (mean)
    emp_m, emp_lo, emp_hi = _mean_ci(agg["NasFilter_Both"]["drift"])

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # theoretical bound: ||Φ_T|| ≤ T·m·τ / λ_min
    for tau in [0.005, 0.01, 0.02]:
        bound = cycles_t * m * tau / lam_min
        ax.plot(cycles_t, bound, ls=":", lw=1.5, alpha=0.7,
                label=f"Bound ($\\tau={tau:.3f}$)")

    ax.plot(cycles_t, emp_m, color="#1a9641", lw=2.5, ls="-",
            marker="*", ms=7, label="NasFilter Empirical Drift")
    ax.fill_between(cycles_t, emp_lo, emp_hi, alpha=0.15, color="#1a9641")

    unf_m, _, _ = _mean_ci(agg["Unfiltered_Borderline"]["drift"])
    ax.plot(cycles_t, unf_m, color="#d7191c", lw=2, ls="--",
            marker="s", ms=5, label="Unfiltered Drift")

    ax.set_xlabel("Retraining Cycle")
    ax.set_ylabel(r"$\|\theta_t - \theta_0\|_2$")
    ax.set_title("Empirical Drift vs. Theoretical Bound (Theorem 1)",
                 fontweight="bold")
    ax.set_xticks(cycles_t)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    _save(fig, "08_drift_bound.png", outdir)


# ══════════════════════════════════════════════════════════════════════════════
#  Master entry point
# ══════════════════════════════════════════════════════════════════════════════

def plot_all(agg, T, X_train, y_train, X_test, y_test,
             ref_model, outdir="visualizations"):
    os.makedirs(outdir, exist_ok=True)
    print("[viz] Generating all figures...")
    plot_performance_curves(agg, T, outdir)
    plot_parameter_drift(agg, T, outdir)
    plot_decision_boundary(X_train, y_train, X_test, y_test, ref_model, outdir)
    plot_filter_metrics(agg, T, outdir)
    plot_influence_distributions(X_train, y_train, X_test, y_test, ref_model, outdir)
    plot_final_comparison(agg, outdir)
    plot_confusion_matrices(X_train, y_train, X_test, y_test, ref_model, outdir)
    plot_drift_bound(agg, T, X_train, y_train, ref_model, outdir)
    print(f"[viz] All 8 figures saved to {outdir}/")
