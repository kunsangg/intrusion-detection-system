import json

import pandas as pd
import pytest

from intrusion_detection import data, hybrid
from intrusion_detection.cli import main


@pytest.fixture(scope="module")
def train(data_dir):
    return data.load(data_dir / data.TRAIN_FILE)


@pytest.fixture(scope="module")
def detector(train):
    return hybrid.HybridDetector(0.1).fit(
        train[data.FEATURES], data.targets(train["label"], "binary")
    )


def test_detects_attacks_and_respects_budget(detector, data_dir):
    test = data.load(data_dir / data.TEST_FILE)
    flagged = detector.predict(test[data.FEATURES]) == "attack"
    assert flagged[(test["label"] != "normal").to_numpy()].mean() > 0.95
    for budget in (0.01, 0.1, 0.3):
        assert (detector.calibration_ <= detector.threshold(budget)).mean() <= budget


def test_larger_budget_never_flags_less(detector, train):
    flagged = [
        (detector.predict(train[data.FEATURES], b) == "attack").sum() for b in (0.05, 0.1, 0.3)
    ]
    assert flagged == sorted(flagged)


def test_anomaly_model_catches_what_the_classifier_never_saw(train):
    without = train[train["label"] != "guess_passwd"]
    hidden = train[train["label"] == "guess_passwd"][data.FEATURES]
    detector = hybrid.HybridDetector(0.1).fit(
        without[data.FEATURES], data.targets(without["label"], "binary")
    )
    assert (detector.predict(hidden) == "attack").all()


def test_explain_agrees_with_predict(detector, train):
    traffic = train[data.FEATURES]
    result = detector.explain(traffic)
    assert (result["prediction"] == detector.predict(traffic)).all()
    assert ((result["detected_by"] == "") == (result["prediction"] == "normal")).all()
    assert result["suspicion"].between(0, 1).all()


def test_folds_hide_each_attack_once(train):
    hidden = [a for fold in hybrid.hidden_attack_folds(train["label"]) for a in fold]
    assert sorted(hidden) == ["guess_passwd", "neptune", "rootkit", "satan"]


@pytest.mark.parametrize("budget", [0, 1, -0.1])
def test_rejects_impossible_budgets(budget):
    with pytest.raises(ValueError, match="budget"):
        hybrid.HybridDetector(budget)


def test_train_hybrid_then_predict(data_dir, tmp_path):
    assert main(["train-hybrid", "--data-dir", str(data_dir), "--false-alarm-budget", "0.1",
                 "--models-dir", str(tmp_path), "--reports-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "hybrid.json").read_text())
    assert set(report["test"]) == {"0.01", "0.02", "0.05", "0.1"}
    output = tmp_path / "out.csv"
    assert main(["predict", str(data_dir / data.TEST_FILE), "--output", str(output),
                 "--model", str(tmp_path / "hybrid.joblib")]) == 0
    assert {"prediction", "suspicion", "detected_by"} <= set(pd.read_csv(output).columns)
