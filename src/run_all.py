"""Run every experiment end to end and save all results and figures.

    python -m src.run_all             # final numbers (1000 bootstrap resamples)
    python -m src.run_all --quick     # fast test run (100 resamples)
"""
import argparse
import time
import warnings
from pathlib import Path

import pandas as pd

from src.data_loading import load_sites
from src.experiments import get_predictions, plot_heatmaps, summarize
from src.pipeline import get_models
from src.recalibration import plot_curves, run as run_recalibration
from src.shift_analysis import (missingness_split, plot_smd, site_classifier_auc,
                                site_coefficients, smd_table)
from src.reliability import reliability_figure

warnings.filterwarnings("ignore") # hides MLP convergence and matplotlib/scipy noise since those are annoying


def main(n_boot):
    t0 = time.time()
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    df = load_sites()

    print(f"[1/3] Cross-site experiments (n_boot={n_boot})...")
    preds = get_predictions(df, get_models())
    results = summarize(df, preds, n_boot=n_boot)
    results.to_csv("results/cross_site_results.csv", index=False)
    for metric in ["auc", "bss_test_ref"]:
        plot_heatmaps(results, metric)

    print("[2/3] Shift analysis...")
    smd = smd_table(df)
    smd.to_csv("results/shift_smd.csv")
    plot_smd(smd)
    site_classifier_auc(df).to_csv("results/shift_site_classifier.csv", index=False)
    site_coefficients(df).to_csv("results/shift_coefficients.csv")
    pd.concat([missingness_split(df, "hungary", "va"),
               missingness_split(df, "cleveland", "va")]
              ).to_csv("results/shift_missingness_split.csv", index=False)

    print("[3/3] Recalibration experiment...")
    rec = run_recalibration(df)
    rec.to_csv("results/recalibration.csv", index=False)
    plot_curves(rec)
    reliability_figure(df)

    print(f"Done in {time.time() - t0:.0f} seconds. See results/ and figures/.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use 100 bootstrap resamples")
    args = ap.parse_args()
    main(100 if args.quick else 1000)