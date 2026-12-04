"""Reliability diagrams: before and after recalibrating Hungary -> VA."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve

from src.data_loading import load_sites, FEATURES
from src.pipeline import get_models
from src.recalibration import fit_intercept_shift


def _panel(ax, y, p, title):
    frac, mean_pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.plot(mean_pred, frac, marker="o")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"{title}\nn={len(y)}, true rate {y.mean():.2f}, "
                 f"mean predicted {p.mean():.2f}", fontsize=9)
    ax.set_xlabel("mean predicted probability")


def reliability_figure(df, path="figures/reliability.png", k=50, seed=0):
    model = get_models()["logreg"]

    def predict(tr, te):
        trd, ted = df[df.site == tr], df[df.site == te]
        m = clone(model).fit(trd[FEATURES], trd["y"])
        return ted["y"].to_numpy(), m.predict_proba(ted[FEATURES])[:, 1]

    y, p = predict("hungary", "va")
    rng = np.random.default_rng(seed)
    while True:                               
        sel = rng.choice(len(y), size=k, replace=False)
        if 0 < y[sel].sum() < k:
            break
    rest = np.setdiff1d(np.arange(len(y)), sel)   
    shift = fit_intercept_shift(p[sel], y[sel])
    y2, p2 = predict("cleveland", "hungary")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    _panel(axes[0], y[rest], p[rest], "Hungary -> VA, before")
    _panel(axes[1], y[rest], shift(p[rest]),
           f"Hungary -> VA, after intercept shift (k={k})")
    _panel(axes[2], y2, p2, "Cleveland -> Hungary, before")
    axes[0].set_ylabel("observed fraction with disease")
    fig.suptitle("Reliability diagrams, logistic regression (points on dashed line = calibrated)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return {"before": (y[rest].mean(), p[rest].mean()),
            "after": (y[rest].mean(), shift(p[rest]).mean())}


if __name__ == "__main__":
    out = reliability_figure(load_sites())
    for name, (true_rate, mean_pred) in out.items():
        print(f"Hungary -> VA {name}: true rate {true_rate:.2f}, mean predicted {mean_pred:.2f}")