"""Train the algorithms, pick one on validation data, then score on the test set."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)
from sklearn.model_selection import train_test_split

from . import data, models


def evaluate(actual: pd.Series, predicted: np.ndarray) -> dict:
    """Score predictions for either task.

    Detection rate and false alarm rate treat any non-normal class as an attack.
    """
    is_attack = (actual != "normal").to_numpy()
    flagged = np.asarray(predicted) != "normal"
    classes = sorted(set(actual) | set(predicted))
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "detection_rate": float(flagged[is_attack].mean()) if is_attack.any() else None,
        "false_alarm_rate": float(flagged[~is_attack].mean()) if (~is_attack).any() else None,
        "per_class": classification_report(
            actual, predicted, output_dict=True, zero_division=0
        ),
        "confusion_matrix": {
            "classes": classes,
            "rows_actual_columns_predicted": confusion_matrix(
                actual, predicted, labels=classes
            ).tolist(),
        },
    }


def novelty_breakdown(test: pd.DataFrame, predicted: np.ndarray, known: set[str]) -> dict:
    """Detection rate for attack types seen in training versus brand new ones."""
    flagged = np.asarray(predicted) != "normal"
    attack = (test["label"] != "normal").to_numpy()
    seen = test["label"].isin(known).to_numpy()
    result = {}
    for name, mask in (("known_attacks", attack & seen), ("novel_attacks", attack & ~seen)):
        count = int(mask.sum())
        result[name] = {
            "records": count,
            "detection_rate": float(flagged[mask].mean()) if count else None,
        }
    return result


def run(
    data_dir: Path, models_dir: Path, reports_dir: Path, task: str,
    algorithms: list[str] | None = None,
) -> dict:
    algorithms = list(algorithms or models.ALGORITHMS)
    train = data.load(data_dir / data.TRAIN_FILE)
    test = data.load(data_dir / data.TEST_FILE)
    y_train, y_test = data.targets(train["label"], task), data.targets(test["label"], task)
    known_attacks = set(train["label"]) - {"normal"}

    fit_x, val_x, fit_y, val_y = train_test_split(
        train[data.FEATURES], y_train, test_size=0.2, stratify=y_train,
        random_state=models.SEED,
    )

    results, fitted = {}, {}
    for name in algorithms:
        started = time.perf_counter()
        pipeline = models.build(name).fit(fit_x, fit_y)
        fit_seconds = time.perf_counter() - started
        predicted = pipeline.predict(test[data.FEATURES])
        results[name] = {
            "fit_seconds": round(fit_seconds, 2),
            "validation": evaluate(val_y, pipeline.predict(val_x)),
            "test": evaluate(y_test, predicted)
            | novelty_breakdown(test, predicted, known_attacks),
        }
        fitted[name] = pipeline
        print(
            f"{name:<20} validation F1 {results[name]['validation']['macro_f1']:.3f}   "
            f"test F1 {results[name]['test']['macro_f1']:.3f}   fit {fit_seconds:.1f}s",
            flush=True,
        )

    # Choose on validation data only. Choosing on the test set would make its
    # score an optimistic estimate of how the model does on unseen traffic.
    best = max(algorithms, key=lambda name: results[name]["validation"]["macro_f1"])

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": fitted[best], "task": task, "algorithm": best},
        models_dir / f"{task}.joblib", compress=3,
    )
    report = {
        "task": task, "selected": best, "train_records": len(fit_x),
        "validation_records": len(val_x), "test_records": len(test), "results": results,
    }
    (reports_dir / f"{task}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / f"{task}.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def to_markdown(report: dict) -> str:
    lines = [
        f"# Results: {report['task']} classification", "",
        f"Selected on validation macro F1: **{report['selected']}**", "",
        f"Trained on {report['train_records']:,} records, validated on "
        f"{report['validation_records']:,}, tested on {report['test_records']:,}.", "",
        "| Algorithm | Validation F1 | Test F1 | Test accuracy | Detection rate "
        "| False alarms | Known attacks | Novel attacks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, result in report["results"].items():
        test = result["test"]
        lines.append(
            f"| {name} | {result['validation']['macro_f1']:.3f} | {test['macro_f1']:.3f} "
            f"| {_percent(test['accuracy'])} | {_percent(test['detection_rate'])} "
            f"| {_percent(test['false_alarm_rate'])} "
            f"| {_percent(test['known_attacks']['detection_rate'])} "
            f"| {_percent(test['novel_attacks']['detection_rate'])} |"
        )
    return "\n".join(lines) + "\n"
