"""Probability metrics and bootstrap confidence intervals.

For binary outcomes, the Brier score is the mean squared probability error and
is better when smaller.  The Brier skill score (BSS) compares that error with a
constant-probability reference forecast::

    BSS = 1 - model_brier / reference_brier

A BSS of 1 is perfect, 0 ties the reference, and a negative value is worse than
the reference.  BSS is undefined if the reference Brier score is zero (for
example, a test set containing only one outcome class).
"""

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def auc(y, p):
    return roc_auc_score(y, p)


def brier(y, p):
    return brier_score_loss(y, p)


def brier_skill(y, p, ref_rate):
    """Return BSS against a forecast that always predicts ``ref_rate``.

    ``ref_rate`` must be a probability.  ``np.nan`` is returned when the
    reference forecast has zero error because the skill score then has a zero
    denominator.
    """
    if not 0 <= ref_rate <= 1:
        raise ValueError("ref_rate must be between 0 and 1")
    ref = brier_score_loss(y, np.full(len(y), ref_rate))
    if np.isclose(ref, 0.0):
        return np.nan
    return 1 - brier_score_loss(y, p) / ref


def bss_test_rate(y, p):
    """BSS against the test set's disease rate.

    This retrospective, prevalence-adjusted score is useful for comparing
    sites with different disease rates.  It is an oracle reference in the
    sense that the target site's prevalence is learned from the test outcomes.
    """
    return brier_skill(y, p, np.mean(y))


def make_bss_fixed_rate(rate):
    """BSS using a fixed reference rate (for example, training prevalence)."""
    return lambda y, p: brier_skill(y, p, rate)


def calibration_gap(y, p):
    """Observed disease rate minus mean predicted probability.

    Positive values mean that the model under-predicts risk on average.
    """
    return float(np.mean(y) - np.mean(p))


def bootstrap_ci(y, p, fn, n_boot=1000, seed=0, alpha=0.05):
    """Resample test patients with replacement; return (estimate, lower, upper)."""
    y, p = np.asarray(y), np.asarray(p)
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    est = fn(y, p)
    rng = np.random.default_rng(seed)
    n, vals = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max(): # The resample has only one class; the AUC undefined
            continue
        vals.append(fn(yb, pb))
    if not vals:
        raise ValueError("no bootstrap resample contained both outcome classes")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, lo, hi
