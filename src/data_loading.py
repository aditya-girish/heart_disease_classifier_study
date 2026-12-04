"""Loads the four UCI Heart Disease sites into one DataFrame with a 'site' column."""

from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

FILES = {"cleveland": "processed.cleveland.data", "hungary": "processed.hungarian.data", "va": "processed.va.data", "switzerland": "processed.switzerland.data"}

NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"] # The numeric features
CAT = ["sex", "cp", "fbs", "restecg", "exang"] # The categorical features
FEATURES = NUM + CAT # 10 features we will use
MAIN_SITES = ["cleveland", "hungary", "va"] # Switzerland limitations as discussed in proposal

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_sites(data_dir=DATA_DIR):
    dfs = []
    for site, fname in FILES.items():
        d = pd.read_csv(Path(data_dir) / fname, header=None, names=COLS, na_values="?")
        d["site"] = site
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)

    df["y"] = (df["num"] > 0).astype(int) # 0 means no disease, 1-4 means disease
    
    # Any zeros here are physiologically impossible so it just means a missing value
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    return df


if __name__ == "__main__":
    df = load_sites()
    print(df.groupby("site")["y"].agg(n="count", disease_rate="mean").round(2))
    print("\nFraction missing per feature and site:")
    print(df.groupby("site")[FEATURES].agg(lambda s: s.isna().mean()).round(2).T)