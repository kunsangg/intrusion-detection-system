"""Adapt the hybrid detector to a new network, and measure what that is worth.

Normal traffic differs between networks, so a detector calibrated on one raises
too many false alarms on another. Adapting retrains it with a sample of normal
traffic from the new network: half to learn from, half to set the threshold.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split

from . import data, hybrid, models
from .train import _percent, evaluate, novelty_breakdown

SAMPLE_SIZE = 2000
SPLITS = 5
NORMAL_KINDS = 25
COMPARED_BUDGETS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1)
LOCAL_FILE = "demo_local_normal.csv"
NETWORK_FILE = "demo_new_network.csv"


def adapt(data_dir: Path, models_dir: Path, sample_path: Path, budget: float) -> Path:
    """Train a detector for the network the normal traffic sample came from."""
    sample = data.load(sample_path)
    if "label" in sample:
        attacks = int((sample["label"] != "normal").sum())
        if attacks:
            raise ValueError(
                f"{Path(sample_path).name}: {attacks:,} records are not labelled normal. "
                "Attacks in the sample would teach the detector to ignore them"
            )
    train = data.load(data_dir / data.TRAIN_FILE)
    detector = hybrid.HybridDetector(budget).fit(
        train[data.FEATURES], data.targets(train["label"], "binary"), sample[data.FEATURES]
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / "adapted.joblib"
    joblib.dump({"pipeline": detector, "task": "binary", "algorithm": "adapted"}, path, compress=3)
    return path


def _simulate(train: pd.DataFrame, kinds: np.ndarray, fold: int, hidden: list[str],
              budget: float) -> dict:
    """Hide some attack types and some kinds of normal traffic, using training data only.

    The hidden and familiar normal traffic, half each, plays the new network.
    """
    seed = models.SEED
    is_normal = (train["label"] == "normal").to_numpy()
    unfamiliar = is_normal & np.isin(kinds, np.arange(NORMAL_KINDS)[fold::hybrid.FOLDS])
    is_hidden = train["label"].isin(hidden).to_numpy()
    familiar, familiar_new = train_test_split(
        train[is_normal & ~unfamiliar], test_size=0.15, random_state=seed
    )
    size = min(len(familiar_new), int(unfamiliar.sum()))
    network = pd.concat([
        familiar_new.sample(size, random_state=seed),
        train[unfamiliar].sample(size, random_state=seed),
    ])[data.FEATURES]
    sample, rest = train_test_split(network, train_size=SAMPLE_SIZE, random_state=seed)
    fit = pd.concat([familiar, train[~is_normal & ~is_hidden]])
    x, y = fit[data.FEATURES], data.targets(fit["label"], "binary")
    attacks = train[is_hidden]

    scores = {}
    for name, local in (("standard", None), ("adapted", sample)):
        detector = hybrid.HybridDetector(budget).fit(x, y, local)
        caught = pd.Series(detector.predict(attacks[data.FEATURES]) == "attack", attacks.index)
        scores[name] = {
            "false_alarm_rate": float((detector.predict(rest) == "attack").mean()),
            "detected": caught.groupby(attacks["label"]).mean().to_dict(),
        }
    return scores


def _split_test(test: pd.DataFrame, split: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set aside normal test records to adapt with. The rest is for scoring."""
    sample = test[test["label"] == "normal"].sample(SAMPLE_SIZE, random_state=split)
    return sample, test.drop(sample.index)


def _score_test_split(train: pd.DataFrame, test: pd.DataFrame, split: int, budget: float,
                      standard: hybrid.HybridDetector) -> dict:
    sample, rest = _split_test(test, split)
    adapted = hybrid.HybridDetector(budget).fit(
        train[data.FEATURES], data.targets(train["label"], "binary"), sample[data.FEATURES]
    )
    known = set(train["label"]) - {"normal"}
    families = data.targets(rest["label"], "family")
    scores = {}
    for name, detector in (("standard", standard), ("adapted", adapted)):
        predicted = detector.predict(rest[data.FEATURES])
        flagged = pd.Series(predicted == "attack", index=rest.index)
        result = evaluate(data.targets(rest["label"], "binary"), predicted)
        novelty = novelty_breakdown(rest, predicted, known)
        scores[name] = {
            **{k: result[k] for k in
               ("accuracy", "macro_f1", "detection_rate", "false_alarm_rate")},
            "novel_detection_rate": novelty["novel_attacks"]["detection_rate"],
            **{f: float(rate) for f, rate in flagged.groupby(families).mean().items()
               if f != "normal"},
        }
        is_attack = (rest["label"] != "normal").to_numpy()
        rarity = detector.rarity(rest[data.FEATURES]).min(axis=1).to_numpy()
        for level in COMPARED_BUDGETS:
            at_level = rarity <= detector.threshold(level)
            scores[name][f"false_alarms@{level}"] = float(at_level[~is_attack].mean())
            scores[name][f"detected@{level}"] = float(at_level[is_attack].mean())
    return scores


def run_evaluation(data_dir: Path, models_dir: Path, reports_dir: Path) -> dict:
    """Compare the standard and adapted detectors, on training data then the test file."""
    train = data.load(data_dir / data.TRAIN_FILE)
    test = data.load(data_dir / data.TEST_FILE)
    # Only opens the detector that `ids train-hybrid` saved on this computer.
    standard = joblib.load(models_dir / "hybrid.joblib")["pipeline"]
    budget = standard.budget

    normal = train["label"] == "normal"
    scaled = hybrid._clip(
        models.build_preprocessor().fit_transform(train.loc[normal, data.FEATURES])
    )
    clusters = MiniBatchKMeans(NORMAL_KINDS, random_state=models.SEED, n_init=3).fit_predict(scaled)
    # Number the kinds by size, so that folds get a mix of large and small ones.
    rank = pd.Series(clusters).value_counts().rank(ascending=False, method="first") - 1
    kinds = np.full(len(train), -1)
    kinds[normal.to_numpy()] = pd.Series(clusters).map(rank).astype(int)

    folds = hybrid.hidden_attack_folds(train["label"])
    jobs = [joblib.delayed(_simulate)(train, kinds, i, h, budget) for i, h in enumerate(folds)]
    jobs += [
        joblib.delayed(_score_test_split)(train, test, split, budget, standard)
        for split in range(SPLITS)
    ]
    workers = max(1, min(len(jobs), (os.cpu_count() or 1) // 4))
    finished = joblib.Parallel(n_jobs=workers)(jobs)
    simulated, tested = finished[:len(folds)], finished[len(folds):]

    report = {"budget": budget, "sample_size": SAMPLE_SIZE, "splits": SPLITS,
              "simulation": {}, "test": {}}
    for name in ("standard", "adapted"):
        detected = [rate for fold in simulated for rate in fold[name]["detected"].values()]
        report["simulation"][name] = {
            "hidden_types_detected": float(np.mean(detected)),
            "false_alarm_rate": float(np.mean([f[name]["false_alarm_rate"] for f in simulated])),
        }
        table = pd.DataFrame([split[name] for split in tested])
        report["test"][name] = {
            "mean": table.mean().to_dict(), "min": table.min().to_dict(),
            "max": table.max().to_dict(),
        }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "adapted.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "adapted.md").write_text(to_markdown(report), encoding="utf-8")
    sample, rest = _split_test(test, 0)
    sample.to_csv(data_dir / LOCAL_FILE, header=False, index=False)
    rest.to_csv(data_dir / NETWORK_FILE, header=False, index=False)
    return report


def to_markdown(report: dict) -> str:
    lines = [
        "# Results: adapting to a new network", "",
        f"Both detectors have a false alarm budget of {report['budget']:.0%}. The adapted one "
        f"was also given {report['sample_size']:,} normal records from the new network.", "",
        "## Simulated new network (training file only)", "",
        "Some attack types and some kinds of normal traffic are hidden from training.", "",
        "| Detector | False alarms | Hidden attack types detected |", "|---|---|---|",
    ]
    for name, row in report["simulation"].items():
        lines.append(f"| {name} | {_percent(row['false_alarm_rate'])} "
                     f"| {_percent(row['hidden_types_detected'])} |")
    lines += [
        "", "## Test file as the new network", "",
        f"{report['sample_size']:,} random normal test records are used to adapt and are left "
        f"out of the scores of both detectors. Mean of {report['splits']} random samples, with "
        "the lowest and highest in brackets.", "",
        "| Measure | Standard | Adapted |", "|---|---|---|",
    ]
    measures = {
        "accuracy": "Accuracy", "macro_f1": "Macro F1", "false_alarm_rate": "False alarms",
        "detection_rate": "Attacks detected", "novel_detection_rate": "Novel attacks",
        "dos": "DoS", "probe": "Probe", "r2l": "R2L", "u2r": "U2R",
    }
    for key, title in measures.items():
        cells = []
        for row in report["test"].values():
            show = "{:.3f}".format if key == "macro_f1" else _percent
            mean, low, high = (row[part].get(key) for part in ("mean", "min", "max"))
            if mean is None:
                cells.append("n/a")
            else:
                cells.append(f"{show(mean)} ({show(low)} to {show(high)})")
        lines.append(f"| {title} | {' | '.join(cells)} |")
    lines += [
        "", "## Trade-off on the test file", "",
        "Mean over the same samples, at different false alarm budgets.", "",
        "| Budget | Standard: false alarms | Standard: detected | Adapted: false alarms "
        "| Adapted: detected |", "|---|---|---|---|---|",
    ]
    for level in COMPARED_BUDGETS:
        cells = [
            _percent(row["mean"].get(f"{measure}@{level}"))
            for row in report["test"].values() for measure in ("false_alarms", "detected")
        ]
        lines.append(f"| {level:.2%} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"
