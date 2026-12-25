import json

import numpy as np
import pandas as pd
import pytest

from intrusion_detection import data, train
from intrusion_detection.cli import main


def test_evaluate_rates():
    actual = pd.Series(["normal"] * 4 + ["attack"] * 4)
    predicted = np.array(["normal"] * 3 + ["attack"] * 4 + ["normal"])
    scores = train.evaluate(actual, predicted)
    assert scores["accuracy"] == 0.75
    assert scores["detection_rate"] == 0.75
    assert scores["false_alarm_rate"] == 0.25


def test_wrong_attack_family_still_counts_as_detected():
    scores = train.evaluate(pd.Series(["normal", "dos"]), np.array(["normal", "probe"]))
    assert scores["accuracy"] == 0.5
    assert scores["detection_rate"] == 1.0


def test_novelty_breakdown():
    test = pd.DataFrame({"label": ["normal", "neptune", "apache2", "apache2"]})
    predicted = np.array(["normal", "attack", "attack", "normal"])
    result = train.novelty_breakdown(test, predicted, {"neptune"})
    assert result["known_attacks"] == {"records": 1, "detection_rate": 1.0}
    assert result["novel_attacks"] == {"records": 2, "detection_rate": 0.5}


@pytest.mark.parametrize("task", data.TASKS)
def test_train_then_predict(data_dir, tmp_path, task):
    folders = ["--models-dir", str(tmp_path / "models"), "--reports-dir", str(tmp_path / "reports")]
    assert main(["train", "--task", task, "--data-dir", str(data_dir),
                 "--algorithms", "naive_bayes", "decision_tree", *folders]) == 0

    report = json.loads((tmp_path / "reports" / f"{task}.json").read_text())
    scores = {n: r["validation"]["macro_f1"] for n, r in report["results"].items()}
    assert scores[report["selected"]] == max(scores.values())
    assert report["results"]["decision_tree"]["test"]["novel_attacks"]["records"] == 15
    assert report["selected"] in (tmp_path / "reports" / f"{task}.md").read_text()

    output = tmp_path / "out.csv"
    assert main(["predict", str(data_dir / data.TEST_FILE), "--output", str(output),
                 "--model", str(tmp_path / "models" / f"{task}.joblib")]) == 0
    result = pd.read_csv(output)
    assert len(result) == 140
    assert result["attack_probability"].between(0, 1).all()


def test_missing_data_gives_a_helpful_error(tmp_path, capsys):
    assert main(["train", "--data-dir", str(tmp_path)]) == 1
    assert "ids download" in capsys.readouterr().err
