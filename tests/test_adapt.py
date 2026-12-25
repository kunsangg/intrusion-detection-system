import pytest

from conftest import make_traffic
from intrusion_detection import adapt, data, hybrid
from intrusion_detection.cli import main


@pytest.fixture(scope="module")
def shifted():
    """Normal traffic from a network that looks unlike the training data."""
    return make_traffic({"normal": 1200}, 7).assign(
        service="domain_u", protocol_type="udp", src_bytes=lambda d: d["src_bytes"] * 40, count=60
    ).reset_index(drop=True)


def test_adapting_cuts_false_alarms_and_still_detects(data_dir, shifted):
    train = data.load(data_dir / data.TRAIN_FILE)
    x, y = train[data.FEATURES], data.targets(train["label"], "binary")
    sample, later = shifted[data.FEATURES].iloc[:600], shifted[data.FEATURES].iloc[600:]
    standard = hybrid.HybridDetector(0.05).fit(x, y)
    adapted = hybrid.HybridDetector(0.05).fit(x, y, sample)
    assert (standard.predict(later) == "attack").mean() > 0.5
    assert (adapted.predict(later) == "attack").mean() < 0.12
    attacks = train[train["label"] != "normal"][data.FEATURES]
    assert (adapted.predict(attacks) == "attack").mean() > 0.9


def test_adapt_command(data_dir, shifted, tmp_path):
    sample = tmp_path / "normal.csv"
    shifted[data.FEATURES].to_csv(sample, header=False, index=False)
    assert main(["adapt", str(sample), "--data-dir", str(data_dir),
                 "--models-dir", str(tmp_path)]) == 0
    assert main(["predict", str(sample), "--model", str(tmp_path / "adapted.joblib")]) == 0


@pytest.mark.parametrize("change, message", [
    (lambda d: d.head(20), "at least 500"),
    (lambda d: d.assign(label=["neptune"] * 3 + ["normal"] * (len(d) - 3)), "3 records are not"),
])
def test_adapt_rejects_unsafe_samples(data_dir, shifted, tmp_path, capsys, change, message):
    sample = tmp_path / "normal.csv"
    change(shifted).to_csv(sample, header=False, index=False)
    assert main(["adapt", str(sample), "--data-dir", str(data_dir),
                 "--models-dir", str(tmp_path)]) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "adapted.joblib").exists()


def test_scoring_never_reuses_adaptation_records():
    test = make_traffic({"normal": 3000, "neptune": 50}, 3).reset_index(drop=True)
    sample, rest = adapt._split_test(test, 0)
    assert len(sample) == adapt.SAMPLE_SIZE and (sample["label"] == "normal").all()
    assert not set(sample.index) & set(rest.index)
    assert len(sample) + len(rest) == len(test)


def test_report_table():
    row = {"accuracy": 0.9, "macro_f1": 0.9, "false_alarm_rate": 0.02, "detection_rate": 0.8}
    stats = {"mean": row, "min": row, "max": row}
    simulated = {"false_alarm_rate": 0.1, "hidden_types_detected": 0.8}
    text = adapt.to_markdown({
        "budget": 0.02, "sample_size": 2000, "splits": 5,
        "simulation": {"standard": simulated, "adapted": simulated},
        "test": {"standard": stats, "adapted": stats},
    })
    assert "| False alarms | 2.0% (2.0% to 2.0%) | 2.0% (2.0% to 2.0%) |" in text
    assert "| U2R | n/a | n/a |" in text
