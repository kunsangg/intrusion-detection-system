"""Classify traffic with a trained model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from . import data
from .hybrid import HybridDetector


def predict(model_path: Path, input_path: Path) -> pd.DataFrame:
    # joblib files can run code when loaded, so only open models you trained.
    saved = joblib.load(model_path)
    pipeline = saved["pipeline"]
    traffic = data.load(input_path)[data.FEATURES]
    described = traffic[["protocol_type", "service"]]
    if isinstance(pipeline, HybridDetector):
        return described.join(pipeline.explain(traffic))
    normal = list(pipeline.classes_).index("normal")
    return described.assign(
        prediction=pipeline.predict(traffic),
        attack_probability=(1 - pipeline.predict_proba(traffic)[:, normal]).round(4),
    )
