"""Classify traffic with a trained model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from . import data


def predict(model_path: Path, input_path: Path) -> pd.DataFrame:
    # joblib files can run code when loaded, so only open models you trained.
    saved = joblib.load(model_path)
    pipeline = saved["pipeline"]
    traffic = data.load(input_path)[data.FEATURES]
    normal = list(pipeline.classes_).index("normal")
    return pd.DataFrame({
        "protocol_type": traffic["protocol_type"],
        "service": traffic["service"],
        "prediction": pipeline.predict(traffic),
        "attack_probability": (1 - pipeline.predict_proba(traffic)[:, normal]).round(4),
    })
