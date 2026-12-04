"""AUC, Brier score, Brier skill score, and bootstrap confidence intervals."""

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def auc(y, p):
    return roc_auc_score(y, p)


def brier(y, p):
    return brier_score_loss(y, p)


def brier_skill(y, p, ref_rate):
    """1 - Brier/Brier_ref, where the reference predicts one constant probability."""
    ref = brier_score_loss(y, np.full(len(y), ref_rate))
    return 1 - brier_score_loss(y, p) / ref


def bss_test_rate(y, p):
    """BSS using the test set's own disease rate as the reference."""
    return brier_skill(y, p, np.mean(y))


def make_bss_fixed_rate(rate):
    """BSS using a fixed reference rate (e.g., the TRAINING site's disease rate)."""
    return lambda y, p: brier_skill(y, p, rate)


def bootstrap_ci(y, p, fn, n_boot=1000, seed=0, alpha=0.05):
    """Resample test patients with replacement; return (estimate, lower, upper)."""
    y, p = np.asarray(y), np.asarray(p)
    est = fn(y, p)
    rng = np.random.default_rng(seed)
    n, vals = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max(): # The resample has only one class; the AUC undefined
            continue
        vals.append(fn(yb, pb))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, lo, hi