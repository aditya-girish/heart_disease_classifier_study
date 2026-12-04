"""Leakage-safe preprocessing + the three models. The imputer and scaler live inside
the Pipeline, so they are fit on the TRAINING site only and then applied to the test site."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loading import NUM, CAT


def make_pipeline(model):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), CAT),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def get_models():
    return {
        "logreg": make_pipeline(LogisticRegression(max_iter=1000)),
        "knn": make_pipeline(KNeighborsClassifier(n_neighbors=15)),
        "mlp": make_pipeline(MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0,
                                   solver="lbfgs", max_iter=2000,
                                   random_state=0)),
    }