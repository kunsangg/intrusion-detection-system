"""The algorithms being compared, each wrapped with its preprocessing."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC

# These span many orders of magnitude, so compress them before scaling.
HEAVY_TAILED = ["duration", "src_bytes", "dst_bytes"]

SEED = 42

ALGORITHMS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    "naive_bayes": lambda: GaussianNB(var_smoothing=1e-2),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=4),
    "decision_tree": lambda: DecisionTreeClassifier(
        min_samples_leaf=5, class_weight="balanced", random_state=SEED
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced",
        n_jobs=4, random_state=SEED,
    ),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(
        class_weight="balanced", random_state=SEED
    ),
}


def build_preprocessor() -> ColumnTransformer:
    log_scale = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()
    )
    return ColumnTransformer([
        ("heavy_tailed", log_scale, HEAVY_TAILED),
        ("numeric", StandardScaler(), [c for c in NUMERIC if c not in HEAVY_TAILED]),
        # Live traffic can contain services never seen in training.
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def build(algorithm: str) -> Pipeline:
    """Return an untrained pipeline: raw NSL-KDD features in, classes out."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    return Pipeline([("preprocess", build_preprocessor()), ("classifier", ALGORITHMS[algorithm]())])
