import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from intrusion_detection import adapt, data, hybrid

APP = str(Path(hybrid.__file__).with_name("dashboard.py"))


@pytest.fixture(scope="module")
def trained(data_dir, tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained")
    hybrid.run(data_dir, folder, folder, 0.1)
    return folder


def open_app(monkeypatch, data_dir, folder):
    monkeypatch.setenv("IDS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("IDS_MODELS_DIR", str(folder))
    monkeypatch.setenv("IDS_REPORTS_DIR", str(folder))
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def metrics(app):
    return {m.label: m.value for m in app.metric}


def test_numbers_match_the_report(monkeypatch, data_dir, trained):
    app = open_app(monkeypatch, data_dir, trained)
    expected = json.loads((trained / "hybrid.json").read_text())["test"]["0.1"]
    shown = metrics(app)
    assert shown["Connections"] == "140"
    assert shown["Attacks caught"] == f"{expected['detection_rate']:.1%}"
    assert shown["Normal traffic flagged"] == f"{expected['false_alarm_rate']:.1%}"


def test_filters_and_budget(monkeypatch, data_dir, trained):
    app = open_app(monkeypatch, data_dir, trained)
    before = int(metrics(app)["Alerts"])
    app.select_slider[0].set_value(0.005).run()
    assert not app.exception
    assert int(metrics(app)["Alerts"]) <= before
    app.multiselect[1].set_value(["telnet"]).run()
    assert not app.exception
    assert metrics(app)["Connections"] == "10"
    assert metrics(app)["Normal traffic flagged"] == "No normal traffic"


def test_explains_what_to_do_before_training(monkeypatch, tmp_path):
    app = open_app(monkeypatch, tmp_path, tmp_path)
    messages = " ".join(info.value for info in app.info)
    assert "ids download" in messages and "ids train-hybrid" in messages


def test_unusual_features_finds_the_odd_one_out(data_dir):
    train = data.load(data_dir / data.TRAIN_FILE)
    detector = hybrid.HybridDetector(0.1).fit(
        train[data.FEATURES], data.targets(train["label"], "binary")
    )
    record = train[train["label"] == "normal"][data.FEATURES].head(1).assign(num_failed_logins=50)
    top = detector.unusual_features(record).iloc[0]
    assert (top["feature"], top["value"], top["normal_average"]) == ("num_failed_logins", 50, 0)
    plain = detector.unusual_features(record.assign(num_failed_logins=0))
    assert np.abs(plain["deviations"]).max() < 5


def test_adapted_detector_and_results(monkeypatch, data_dir, trained, tmp_path):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True)
    shutil.copy(tmp_path / "hybrid.joblib", tmp_path / "adapted.joblib")
    levels = {f"{m}@{b}": 0.5 for m in ("false_alarms", "detected") for b in adapt.COMPARED_BUDGETS}
    report = {"sample_size": 2000, "splits": 5,
              "test": {"standard": {"mean": levels}, "adapted": {"mean": levels}}}
    (tmp_path / "adapted.json").write_text(json.dumps(report))
    app = open_app(monkeypatch, data_dir, tmp_path)
    assert "Adapting to a new network" in [s.value for s in app.subheader]
    assert app.sidebar.radio[0].options == ["Standard", "Adapted"]
    app.sidebar.radio[0].set_value("Adapted").run()
    assert not app.exception


def test_uploads(monkeypatch, data_dir, trained):
    app = open_app(monkeypatch, data_dir, trained)
    app.sidebar.radio[0].set_value("Upload a file").run()
    assert "Upload a traffic file" in app.info[0].value

    traffic = data.load(data_dir / data.TEST_FILE)[data.FEATURES]
    content = traffic.to_csv(header=False, index=False).encode()
    app.file_uploader[0].set_value(("traffic.csv", content, "text/csv")).run()
    assert not app.exception
    # Without labels there is nothing to score against.
    assert set(metrics(app)) == {"Connections", "Alerts", "Share flagged"}

    app.file_uploader[0].set_value(("bad.csv", b"1,2,3\n", "text/csv")).run()
    assert not app.exception
    assert "bad.csv: expected 41 to 43 columns" in app.error[0].value
