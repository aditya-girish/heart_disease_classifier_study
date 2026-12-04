"""Why do results differ across sites? Feature shift, site classifier, coefficients,
and a missing-data split."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data_loading import load_sites, FEATURES, NUM, MAIN_SITES
from src.pipeline import make_pipeline, get_models

# Numeric plus binary features. cp and restecg are category codes, so a mean difference
# on them is not meaningful and we leave them out of this table.
SMD_FEATURES = NUM + ["sex", "fbs", "exang"]


def smd_table(df, sites=MAIN_SITES):
    """Standardized mean difference per feature for each pair of sites:
    (mean_a - mean_b) / pooled SD, computed on non-missing values only.
    Positive = site a is higher. |SMD| above ~0.5 is a large difference."""
    cols = {}
    for a, b in combinations(sites, 2):
        da, db = df[df.site == a], df[df.site == b]
        vals = {}
        for f in SMD_FEATURES:
            xa, xb = da[f].dropna(), db[f].dropna()
            pooled = np.sqrt((xa.var() + xb.var()) / 2)
            vals[f] = (xa.mean() - xb.mean()) / pooled
        cols[f"{a} - {b}"] = vals
    return pd.DataFrame(cols)


def plot_smd(smd, path="figures/shift_smd.png"):
    plt.figure(figsize=(6, 4.5))
    sns.heatmap(smd, annot=True, fmt=".2f", cmap="RdBu", center=0)
    plt.title("Standardized mean difference between sites\n(positive = first site higher)")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def site_classifier_auc(df, sites=MAIN_SITES, seed=0):
    """Can a model tell which hospital a patient came from? AUC near 0.5 = sites look
    alike, near 1.0 = very different. Cross-validated, so it is honest."""
    rows = []
    for a, b in combinations(sites, 2):
        d = df[df.site.isin([a, b])]
        y = (d.site == b).astype(int).to_numpy()
        model = make_pipeline(LogisticRegression(max_iter=1000))
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        p = cross_val_predict(model, d[FEATURES], y, cv=cv, method="predict_proba")[:, 1]
        rows.append({"site_a": a, "site_b": b, "auc": roc_auc_score(y, p)})
    return pd.DataFrame(rows)


def site_coefficients(df, sites=MAIN_SITES):
    """Logistic regression coefficients fit separately at each site. A sign flip or big
    size change means the feature relates to disease differently at that hospital."""
    out = {}
    for s in sites:
        d = df[df.site == s]
        m = make_pipeline(LogisticRegression(max_iter=1000)).fit(d[FEATURES], d["y"])
        names = m.named_steps["pre"].get_feature_names_out()
        out[s] = pd.Series(m.named_steps["model"].coef_[0], index=names)
    return pd.DataFrame(out)


def missingness_split(df, train_site, test_site, model_name="logreg"):
    """Train at one site, then compare predictions on test-site patients who have any
    missing feature versus those with complete data."""
    tr = df[df.site == train_site]
    te = df[df.site == test_site].copy()
    m = get_models()[model_name].fit(tr[FEATURES], tr["y"])
    te["p"] = m.predict_proba(te[FEATURES])[:, 1]
    te["has_missing"] = te[FEATURES].isna().any(axis=1)
    rows = []
    for flag, g in te.groupby("has_missing"):
        rows.append({"train": train_site, "test": test_site, "has_missing": flag,
                     "n": len(g), "true_rate": g.y.mean(), "mean_pred": g.p.mean(),
                     "gap": g.y.mean() - g.p.mean(),
                     "auc": roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else np.nan})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_sites()

    smd = smd_table(df)
    smd.to_csv("results/shift_smd.csv")
    plot_smd(smd)
    print("Standardized mean differences:\n", smd.round(2), "\n")

    clf = site_classifier_auc(df)
    clf.to_csv("results/shift_site_classifier.csv", index=False)
    print("Site classifier AUC:\n", clf.round(2), "\n")

    coefs = site_coefficients(df)
    coefs.to_csv("results/shift_coefficients.csv")
    print("Per-site logistic regression coefficients:\n", coefs.round(2), "\n")

    miss = pd.concat([missingness_split(df, "hungary", "va"),
                      missingness_split(df, "cleveland", "va")])
    miss.to_csv("results/shift_missingness_split.csv", index=False)
    print("Missing-data split on VA:\n", miss.round(2).to_string(index=False))