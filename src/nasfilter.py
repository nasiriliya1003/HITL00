"""
nasfilter.py
------------
Core NasFilter implementation.
  - Influence function computation (exact, logistic regression)
  - Reference distribution establishment
  - Per-correction filtering decision
  - Drift tracking utilities
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import expit          # sigmoid
from typing import Tuple, Dict, Optional


# ══════════════════════════════════════════════════════════════════════════════
#  Hessian and influence utilities
# ══════════════════════════════════════════════════════════════════════════════

def logistic_hessian(model: LogisticRegression,
                     X: np.ndarray) -> np.ndarray:
    """
    Exact Hessian of L2-regularised logistic-regression loss.
    H = (1/n) Σ p_i(1-p_i) x_i x_i^T  +  λ I
    Shape: (d, d) where d = n_features + 1 (bias appended).
    """
    Xb   = _add_bias(X)
    p    = expit(Xb @ _params(model))      # (n,)
    w    = p * (1 - p)                      # per-sample weight
    H    = (Xb.T * w) @ Xb / len(X)        # (d, d)
    lam  = model.C ** -1                    # sklearn: C = 1/λ
    H   += lam * np.eye(H.shape[0])
    return H


def loss_gradient(model: LogisticRegression,
                  X: np.ndarray,
                  y: np.ndarray) -> np.ndarray:
    """
    Gradient of the empirical loss w.r.t. parameters θ = [w, b].
    ∇L = -(1/n) Σ (y_i - p_i) x_i  +  λ θ
    Shape: (d,)
    """
    Xb   = _add_bias(X)
    p    = expit(Xb @ _params(model))
    resid = y - p
    grad  = -(Xb.T @ resid) / len(X)
    lam   = model.C ** -1
    grad += lam * _params(model)
    return grad


def projected_influence(model: LogisticRegression,
                        z_X: np.ndarray,
                        z_y: np.ndarray,
                        H_inv: np.ndarray,
                        g_maj: np.ndarray) -> np.ndarray:
    """
    Compute projected influence scores for each correction z_i.

    I(z_i) = -∇_θ ℓ(z_i)^T  H^{-1}  g_maj

    Parameters
    ----------
    z_X    : correction features  (m, d_raw)
    z_y    : correction labels    (m,)
    H_inv  : inverse Hessian      (d, d)
    g_maj  : majority gradient    (d,)

    Returns
    -------
    scores : (m,)  projected influence score per correction
    """
    Xb    = _add_bias(z_X)                      # (m, d)
    p     = expit(Xb @ _params(model))           # (m,)
    grads = -(Xb * (z_y - p)[:, None])          # (m, d)  per-sample ∇ℓ
    # I(z_i) = -grad_i^T H^{-1} g_maj
    Hinv_gmaj = H_inv @ g_maj                    # (d,)
    scores    = -(grads @ Hinv_gmaj)             # (m,)
    return scores


# ══════════════════════════════════════════════════════════════════════════════
#  NasFilter
# ══════════════════════════════════════════════════════════════════════════════

class NasFilter:
    """
    Non-Asymmetric Influence Filtering (NasFilter).

    Usage
    -----
    nf = NasFilter(k=3.0)
    nf.fit(reference_model, X_ref, y_ref)          # establish boundaries
    accepted_mask = nf.filter(model, X_corr, y_corr)
    """

    def __init__(self, k: float = 3.0):
        self.k   = k
        self.mu_: Optional[float]      = None
        self.std_: Optional[float]     = None
        self.lb_: Optional[float]      = None
        self.ub_: Optional[float]      = None
        self.H_inv_: Optional[np.ndarray] = None
        self.g_maj_: Optional[np.ndarray] = None
        self.ref_scores_: Optional[np.ndarray] = None

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, model: LogisticRegression,
            X_ref: np.ndarray,
            y_ref: np.ndarray) -> "NasFilter":
        """Establish reference distribution from clean dataset."""
        H          = logistic_hessian(model, X_ref)
        self.H_inv_ = np.linalg.inv(H)
        self.g_maj_ = loss_gradient(model, X_ref, y_ref)

        # Score every reference point to build distribution P_0
        self.ref_scores_ = projected_influence(
            model, X_ref, y_ref, self.H_inv_, self.g_maj_
        )
        self.mu_  = float(np.mean(self.ref_scores_))
        self.std_ = float(np.std(self.ref_scores_))
        self.lb_  = self.mu_ - self.k * self.std_
        self.ub_  = self.mu_ + self.k * self.std_
        return self

    def score(self, model: LogisticRegression,
              X_corr: np.ndarray,
              y_corr: np.ndarray) -> np.ndarray:
        """Return projected influence scores for correction batch."""
        # Recompute H_inv at current model (stays as reference for simplicity)
        return projected_influence(
            model, X_corr, y_corr, self.H_inv_, self.g_maj_
        )

    def filter(self, model: LogisticRegression,
               X_corr: np.ndarray,
               y_corr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Returns
        -------
        accepted_mask : bool array (m,)
        scores        : float array (m,)
        info          : dict with filter statistics
        """
        scores        = self.score(model, X_corr, y_corr)
        accepted_mask = (scores >= self.lb_) & (scores <= self.ub_)
        info = {
            "n_total":    len(y_corr),
            "n_accepted": int(accepted_mask.sum()),
            "n_rejected": int((~accepted_mask).sum()),
            "lb": self.lb_,
            "ub": self.ub_,
            "mu": self.mu_,
            "std": self.std_,
        }
        return accepted_mask, scores, info

    @property
    def boundaries(self):
        return self.lb_, self.ub_


# ══════════════════════════════════════════════════════════════════════════════
#  Drift tracker
# ══════════════════════════════════════════════════════════════════════════════

class DriftTracker:
    """Record ||θ_t - θ_0||_2 and per-metric evolution across cycles."""

    def __init__(self, theta_0: np.ndarray):
        self.theta_0    = theta_0.copy()
        self.drifts:    list = [0.0]
        self.metrics:   list = []        # list of dicts: {acc, f1, auc, cycle}

    def record(self, theta_t: np.ndarray, metric_dict: dict):
        drift = float(np.linalg.norm(theta_t - self.theta_0))
        self.drifts.append(drift)
        self.metrics.append(metric_dict)

    def as_arrays(self):
        return np.array(self.drifts)


# ══════════════════════════════════════════════════════════════════════════════
#  Private helpers
# ══════════════════════════════════════════════════════════════════════════════

def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.c_[X, np.ones(len(X))]


def _params(model: LogisticRegression) -> np.ndarray:
    """Concatenate coef and intercept into single vector [w, b]."""
    return np.append(model.coef_[0], model.intercept_[0])
