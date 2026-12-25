"""Hybrid detector: a classifier for known attacks plus a model of normal traffic.

The classifier recognises patterns like the attacks it was trained on. The
anomaly model only ever sees normal traffic and reports whatever does not fit.
A record is flagged when either finds it more suspicious than nearly all of a
held-out set of normal traffic. How much normal traffic may be flagged by
mistake is the false alarm budget.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from . import data, models
from .train import _percent, evaluate, novelty_breakdown

DEFAULT_BUDGET = 0.02
REPORTED_BUDGETS = (0.01, 0.02, 0.05)
FOLDS = 5
MIN_LOCAL = 500


def _clip(values: np.ndarray) -> np.ndarray:
    # Features that barely vary in normal traffic can scale to huge numbers.
    return np.clip(values, -20, 20)


def _build_anomaly_model():
    return make_pipeline(
        models.build_preprocessor(),
        FunctionTransformer(_clip),
        PCA(n_components=20, random_state=models.SEED),
        GaussianMixture(
            n_components=12, reg_covar=1e-3, max_iter=60, random_state=models.SEED
        ),
    )


class HybridDetector:
    """Flags records as "attack" or "normal" within a false alarm budget."""

    def __init__(self, budget: float = DEFAULT_BUDGET, use_anomaly: bool = True):
        if not 0 < budget < 1:
            raise ValueError("false alarm budget must be between 0 and 1")
        self.budget = budget
        self.use_anomaly = use_anomaly

    def fit(
        self, traffic: pd.DataFrame, labels: pd.Series, local_normal: pd.DataFrame | None = None
    ) -> HybridDetector:
        """Train on raw features and their "normal" or "attack" labels.

        local_normal is optional normal traffic from the network to protect. Half
        is added to the training data and half sets the threshold, so the false
        alarm budget refers to that network instead of the training data.
        """
        is_normal = (labels == "normal").to_numpy()
        normal = traffic[is_normal]
        if local_normal is None:
            normal, calibration = train_test_split(
                normal, test_size=0.2, random_state=models.SEED
            )
        else:
            if len(local_normal) < MIN_LOCAL:
                raise ValueError(
                    f"need at least {MIN_LOCAL} normal records to adapt, got {len(local_normal)}"
                )
            learn, calibration = train_test_split(
                local_normal, test_size=0.5, random_state=models.SEED
            )
            normal = pd.concat([normal, learn])
        self.classifier_ = models.build("random_forest").fit(
            pd.concat([normal, traffic[~is_normal]]),
            np.repeat(["normal", "attack"], [len(normal), int((~is_normal).sum())]),
        )
        self.anomaly_ = _build_anomaly_model().fit(normal) if self.use_anomaly else None
        self.references_ = {k: np.sort(v) for k, v in self._raw_scores(calibration).items()}
        self.calibration_ = np.sort(self.rarity(calibration).min(axis=1).to_numpy())
        return self

    def _raw_scores(self, traffic: pd.DataFrame) -> dict[str, np.ndarray]:
        attack = list(self.classifier_.classes_).index("attack")
        scores = {"classifier": self.classifier_.predict_proba(traffic)[:, attack]}
        if self.anomaly_ is not None:
            scores["anomaly"] = -self.anomaly_.score_samples(traffic)
        return scores

    def rarity(self, traffic: pd.DataFrame) -> pd.DataFrame:
        """Share of held-out normal traffic at least as suspicious, per detector.

        This puts both detectors on one scale. Lower means more suspicious.
        """
        columns = {}
        for name, scores in self._raw_scores(traffic).items():
            reference = self.references_[name]
            at_least = len(reference) - np.searchsorted(reference, scores, side="left")
            columns[name] = (at_least + 1) / (len(reference) + 1)
        return pd.DataFrame(columns, index=traffic.index)

    def threshold(self, budget: float | None = None) -> float:
        """Largest rarity that flags no more than the budget of held-out normals."""
        values, counts = np.unique(self.calibration_, return_counts=True)
        allowed = values[counts.cumsum() / len(self.calibration_) <= (budget or self.budget)]
        return float(allowed[-1]) if len(allowed) else 0.0

    def predict(self, traffic: pd.DataFrame, budget: float | None = None) -> np.ndarray:
        flagged = self.rarity(traffic).min(axis=1) <= self.threshold(budget)
        return np.where(flagged, "attack", "normal")

    def explain(self, traffic: pd.DataFrame) -> pd.DataFrame:
        """Predictions, how suspicious each record is, and what raised the alert."""
        return self.explain_rarity(self.rarity(traffic))

    def explain_rarity(self, rarity: pd.DataFrame, budget: float | None = None) -> pd.DataFrame:
        """Like explain, for scores already computed, so budgets are cheap to compare."""
        flagged = rarity.min(axis=1) <= self.threshold(budget)
        return pd.DataFrame({
            "prediction": np.where(flagged, "attack", "normal"),
            "suspicion": (1 - rarity.min(axis=1)).round(4),
            "detected_by": rarity.idxmin(axis=1).where(flagged, ""),
        })

    def unusual_features(self, record: pd.DataFrame, count: int = 6) -> pd.DataFrame:
        """The numeric features of one record that are furthest from normal traffic."""
        steps = self.anomaly_[0].named_transformers_
        logs, plain = steps["heavy_tailed"][-1], steps["numeric"]
        names = [*models.HEAVY_TAILED, *plain.feature_names_in_]
        values = record.iloc[0][names].to_numpy(dtype=float)
        split = len(models.HEAVY_TAILED)
        scaled = np.concatenate([np.log1p(values[:split]), values[split:]])
        mean = np.concatenate([logs.mean_, plain.mean_])
        deviations = (scaled - mean) / np.concatenate([logs.scale_, plain.scale_])
        typical = np.concatenate([np.expm1(logs.mean_), plain.mean_])
        order = np.argsort(-np.abs(deviations), kind="stable")[:count]
        return pd.DataFrame({
            "feature": np.array(names)[order], "value": values[order],
            "normal_average": typical[order], "deviations": deviations[order],
        })


def hidden_attack_folds(labels: pd.Series) -> list[list[str]]:
    """Deal attack types into folds, spreading each family and size around."""
    folds: list[list[str]] = [[] for _ in range(FOLDS)]
    position = 0
    for attacks in data.ATTACK_FAMILIES.values():
        for attack in labels[labels.isin(attacks)].value_counts().index:
            folds[position % FOLDS].append(attack)
            position += 1
    return [fold for fold in folds if fold]


def _score_fold(train: pd.DataFrame, hidden: list[str], budget: float) -> dict:
    """Train without some attack types, then measure how many are still caught."""
    is_hidden = train["label"].isin(hidden)
    fit, held_out = train_test_split(
        train[~is_hidden], test_size=0.2, random_state=models.SEED
    )
    normal = held_out[held_out["label"] == "normal"][data.FEATURES]
    unseen = train[is_hidden]
    x, y = fit[data.FEATURES], data.targets(fit["label"], "binary")
    detectors = {
        "gradient_boosting (previous)": models.build("gradient_boosting"),
        "random_forest, calibrated": HybridDetector(budget, use_anomaly=False),
        "hybrid": HybridDetector(budget),
    }
    scores = {}
    for name, detector in detectors.items():
        detector.fit(x, y)
        caught = pd.Series(detector.predict(unseen[data.FEATURES]) == "attack", index=unseen.index)
        scores[name] = {
            "false_alarm_rate": float((detector.predict(normal) == "attack").mean()),
            "detected": caught.groupby(unseen["label"]).mean().to_dict(),
        }
    return scores


def hidden_attack_validation(train: pd.DataFrame, budget: float) -> dict:
    """Estimate detection of new attack types without touching the test file."""
    folds = hidden_attack_folds(train["label"])
    workers = max(1, min(len(folds), (os.cpu_count() or 1) // 4))
    scores = joblib.Parallel(n_jobs=workers)(
        joblib.delayed(_score_fold)(train, hidden, budget) for hidden in folds
    )
    summary = {}
    for name in scores[0]:
        detected = {a: rate for fold in scores for a, rate in fold[name]["detected"].items()}
        summary[name] = {
            # Every attack type counts equally, however many records it has.
            "hidden_types_detected": float(np.mean(list(detected.values()))),
            "false_alarm_rate": float(np.mean([f[name]["false_alarm_rate"] for f in scores])),
            "per_type": detected,
        }
    return summary


def run(data_dir: Path, models_dir: Path, reports_dir: Path, budget: float) -> dict:
    train = data.load(data_dir / data.TRAIN_FILE)
    test = data.load(data_dir / data.TEST_FILE)
    detector = HybridDetector(budget)  # reject a bad budget before the slow part
    validation = hidden_attack_validation(train, budget)

    detector.fit(train[data.FEATURES], data.targets(train["label"], "binary"))
    actual = data.targets(test["label"], "binary")
    families = data.targets(test["label"], "family")
    known = set(train["label"]) - {"normal"}
    results = {}
    for level in sorted({budget, *REPORTED_BUDGETS}):
        predicted = detector.predict(test[data.FEATURES], level)
        flagged = pd.Series(predicted == "attack", index=test.index)
        results[str(level)] = (
            evaluate(actual, predicted)
            | novelty_breakdown(test, predicted, known)
            | {"flagged_by_family": flagged.groupby(families).mean().to_dict(),
               "flagged_by_label": flagged.groupby(test["label"]).mean().to_dict()}
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": detector, "task": "binary", "algorithm": "hybrid"},
        models_dir / "hybrid.joblib", compress=3,
    )
    report = {"budget": budget, "hidden_attack_validation": validation, "test": results}
    (reports_dir / "hybrid.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "hybrid.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(report: dict) -> str:
    lines = [
        "# Results: hybrid detector", "",
        f"False alarm budget: **{report['budget']:.0%}** of held-out normal training traffic.", "",
        "## Hidden attack validation (training file only)", "",
        "Each attack type is removed from training once, then used to test the detector.", "",
        "| Method | Hidden attack types detected | False alarms |", "|---|---|---|",
    ]
    for name, row in report["hidden_attack_validation"].items():
        lines.append(
            f"| {name} | {_percent(row['hidden_types_detected'])} "
            f"| {_percent(row['false_alarm_rate'])} |"
        )
    lines += [
        "", "## Test file", "",
        "| Budget | Accuracy | Macro F1 | Attacks detected | False alarms | Known attacks "
        "| Novel attacks | DoS | Probe | R2L | U2R |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for level, row in report["test"].items():
        family = row["flagged_by_family"]
        cells = [
            f"{float(level):.0%}", _percent(row["accuracy"]), f"{row['macro_f1']:.3f}",
            *map(_percent, (
                row["detection_rate"], row["false_alarm_rate"],
                row["known_attacks"]["detection_rate"], row["novel_attacks"]["detection_rate"],
                *(family.get(name) for name in data.ATTACK_FAMILIES),
            )),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
