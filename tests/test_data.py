import io

import pandas as pd
import pytest

from intrusion_detection import data


def test_schema_matches_nsl_kdd():
    assert len(data.FEATURES) == len(set(data.FEATURES)) == 41
    assert len(data.NUMERIC) == 38
    assert not {"label", "difficulty"} & set(data.FEATURES)


def test_every_attack_has_exactly_one_family():
    attacks = [a for group in data.ATTACK_FAMILIES.values() for a in group]
    assert len(attacks) == len(set(attacks)) == 39


def test_targets():
    labels = pd.Series(["normal", "neptune", "nmap", "phf", "perl"])
    assert data.targets(labels, "binary").tolist() == ["normal"] + ["attack"] * 4
    assert data.targets(labels, "family").tolist() == ["normal", "dos", "probe", "r2l", "u2r"]
    with pytest.raises(ValueError, match="mystery"):
        data.targets(pd.Series(["mystery"]), "binary")


@pytest.mark.parametrize("width", [41, 42, 43])
def test_load_accepts_each_layout(data_dir, tmp_path, width):
    path = tmp_path / "traffic.txt"
    data.load(data_dir / data.TEST_FILE).iloc[:, :width].to_csv(path, header=False, index=False)
    assert list(data.load(path).columns) == data.COLUMNS[:width]


def test_load_rejects_bad_files(data_dir, tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("1,2,3\n")
    with pytest.raises(ValueError, match="expected 41 to 43 columns"):
        data.load(path)
    frame = data.load(data_dir / data.TEST_FILE).astype(object)
    frame.iloc[0, frame.columns.get_loc("src_bytes")] = "oops"
    frame.to_csv(path, header=False, index=False)
    with pytest.raises(ValueError, match="src_bytes"):
        data.load(path)


def test_git_blob_hash_matches_git():
    # The well-known hash Git gives an empty file.
    assert data.git_blob_hash(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_download_refuses_tampered_files(tmp_path, monkeypatch):
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"tampered"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        data.download(tmp_path)
    assert list(tmp_path.iterdir()) == []
