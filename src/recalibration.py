"""Does a small local sample fix calibration after moving to a new hospital?"""
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.data_loading import load_sites, FEATURES, MAIN_SITES
from src.metrics import auc, bss_test_rate
from src.pipeline import get_models

EPS = 1e-4


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_intercept_shift(p, y):
    """Add one constant to the logit so the mean predicted probability matches the
    observed disease rate in the local sample."""
    z, rate = logit(p), y.mean()
    delta = brentq(lambda d: sigmoid(z + d).mean() - rate, -15, 15)
    return lambda q: sigmoid(logit(q) + delta)


def fit_platt(p, y):
    """Platt scaling: fit a logistic regression on the logit of the model's output
    (adjusts both intercept and slope). Mild regularization keeps tiny samples stable."""
    lr = LogisticRegression(C=1.0).fit(logit(p).reshape(-1, 1), y)
    return lambda q: lr.predict_proba(logit(q).reshape(-1, 1))[:, 1]


def recal_curve(y, p, ks=(0, 10, 25, 50), n_repeats=100, seed=0):
    """Each repeat: split the target site 50/50 into a pool (to draw k calibration
    patients from) and a fixed evaluation half. Score BSS and AUC on the evaluation half."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    store = {}
    for r in range(n_repeats):
        pool, ev = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed + r)
        for k in ks:
            if k == 0:
                variants = {"none": lambda q: q}
            else:
                for _ in range(100):                     # need both classes in the sample
                    sel = rng.choice(pool, size=k, replace=False)
                    if 0 < y[sel].sum() < k:
                        break
                else:
                    continue
                variants = {"intercept": fit_intercept_shift(p[sel], y[sel]),
                            "platt": fit_platt(p[sel], y[sel])}
            for name, f in variants.items():
                q = f(p[ev])
                store.setdefault((name, k), []).append(
                    (bss_test_rate(y[ev], q), auc(y[ev], q)))
    rows = []
    for (name, k), vals in store.items():
        a = np.array(vals)
        rows.append({"method": name, "k": k, "n_ok": len(a),
                     "bss_mean": a[:, 0].mean(),
                     # These quantify variability across random calibration/evaluation
                     # samples. They are percentiles, not confidence limits.
                     "bss_p025": np.percentile(a[:, 0], 2.5),
                     "bss_p975": np.percentile(a[:, 0], 97.5),
                     "auc_mean": a[:, 1].mean()})
    return pd.DataFrame(rows)


def run(df, model_name="logreg"):
    model = get_models()[model_name]
    frames = []
    for tr, te in permutations(MAIN_SITES, 2):
        trd, ted = df[df.site == tr], df[df.site == te]
        m = clone(model).fit(trd[FEATURES], trd["y"])
        y = ted["y"].to_numpy()
        p = m.predict_proba(ted[FEATURES])[:, 1]
        c = recal_curve(y, p)
        c.insert(0, "test", te)
        c.insert(0, "train", tr)
        c.insert(0, "model", model_name)
        frames.append(c)
    return pd.concat(frames, ignore_index=True)


def plot_curves(res, path="figures/recalibration_bss.png"):
    pairs = list(permutations(MAIN_SITES, 2))
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, (tr, te) in zip(axes.ravel(), pairs):
        g = res[(res.train == tr) & (res.test == te)]
        base = g[g.method == "none"].iloc[0]
        for meth in ["intercept", "platt"]:
            h = g[g.method == meth].sort_values("k")
            x = np.array([0] + list(h.k))
            mean = np.array([base.bss_mean] + list(h.bss_mean))
            low = np.array([base.bss_p025] + list(h.bss_p025))
            high = np.array([base.bss_p975] + list(h.bss_p975))
            line = ax.plot(x, mean, marker="o", label=meth)[0]
            ax.fill_between(x, low, high, color=line.get_color(), alpha=0.12)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_title(f"{tr} -> {te}", fontsize=10)
        ax.set_xlabel("local patients used for recalibration")
    axes[0, 0].set_ylabel("Brier skill score")
    axes[1, 0].set_ylabel("Brier skill score")
    axes[0, 0].legend()
    fig.suptitle("Brier skill score vs. local recalibration data\n"
                 "bands show 2.5th-97.5th percentiles across random samples")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df = load_sites()
    res = run(df)
    res.to_csv("results/recalibration.csv", index=False)
    plot_curves(res)
    print(res[["train", "test", "method", "k", "bss_mean", "auc_mean"]]
          .round(3).to_string(index=False))
