"""Train-site x test-site experiments for every model."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data_loading import load_sites, FEATURES, MAIN_SITES
from src.metrics import (auc, brier, bss_test_rate, calibration_gap,
                         make_bss_fixed_rate, bootstrap_ci)
from src.pipeline import get_models


def get_predictions(df, models, sites=MAIN_SITES, n_repeats=5, n_splits=5, seed=0):
    """Returns {(model, train_site, test_site): (y_true, predicted_prob)}.
    Different sites: fit on train site, predict test site.
    Same site: out-of-fold predictions from repeated stratified CV, averaged over repeats."""
    preds = {}
    for name, model in models.items():
        for tr in sites:
            tr_df = df[df.site == tr]
            for te in sites:
                if tr == te:
                    ps = []
                    for r in range(n_repeats):
                        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
                        ps.append(cross_val_predict(clone(model), tr_df[FEATURES],
                                                    tr_df["y"], cv=cv,
                                                    method="predict_proba")[:, 1])
                    y, p = tr_df["y"].to_numpy(), np.mean(ps, axis=0)
                else:
                    te_df = df[df.site == te]
                    m = clone(model).fit(tr_df[FEATURES], tr_df["y"])
                    y, p = te_df["y"].to_numpy(), m.predict_proba(te_df[FEATURES])[:, 1]
                preds[(name, tr, te)] = (y, p)
    return preds


def summarize(df, preds, n_boot=1000, seed=0):
    """One row per (model, train, test) with estimates and 95% bootstrap CIs."""
    prev = df.groupby("site")["y"].mean()
    rows = []
    for (name, tr, te), (y, p) in preds.items():
        test_rate = float(np.mean(y))
        row = {"model": name, "train": tr, "test": te, "n_test": len(y),
               "test_prevalence": test_rate,
               "mean_predicted_risk": float(np.mean(p)),
               "calibration_gap": calibration_gap(y, p),
               "brier_reference_test_rate": test_rate * (1 - test_rate)}
        specs = {"auc": auc, "brier": brier, "bss_test_ref": bss_test_rate,
                 "bss_train_ref": make_bss_fixed_rate(prev[tr])}
        for k, fn in specs.items():
            row[k], row[k + "_lo"], row[k + "_hi"] = bootstrap_ci(y, p, fn, n_boot, seed)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_heatmaps(results, metric="auc", outdir="figures"):
    for name, g in results.groupby("model"):
        M = g.pivot(index="train", columns="test", values=metric).loc[MAIN_SITES, MAIN_SITES]
        plt.figure(figsize=(4.8, 4))
        if metric == "auc":
            sns.heatmap(M, annot=True, fmt=".2f", cmap="viridis", vmin=0.5, vmax=1)
        else:
            sns.heatmap(M, annot=True, fmt=".2f", cmap="RdBu", center=0)
        plt.title(f"{name}: {metric}\n(rows = train site, cols = test site)")
        plt.tight_layout()
        plt.savefig(f"{outdir}/{metric}_{name}.png", dpi=200)
        plt.close()


if __name__ == "__main__":
    df = load_sites()
    preds = get_predictions(df, get_models())
    results = summarize(df, preds, n_boot=200)   # use 1000 for final numbers
    results.to_csv("results/cross_site_results.csv", index=False)
    for metric in ["auc", "bss_test_ref"]:
        plot_heatmaps(results, metric)
    print(results[["model", "train", "test", "auc", "auc_lo", "auc_hi", "bss_test_ref"]]
          .round(2).to_string(index=False))
