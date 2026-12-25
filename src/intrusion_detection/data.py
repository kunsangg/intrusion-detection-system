"""NSL-KDD schema, download, loading and labelling."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

CATEGORICAL = ["protocol_type", "service", "flag"]

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]

# "label" is the attack name. "difficulty" describes how hard a record was for
# the dataset authors' own classifiers, so it must never be used as a feature.
COLUMNS = [*FEATURES, "label", "difficulty"]

ATTACK_FAMILIES = {
    "dos": [
        "apache2", "back", "land", "mailbomb", "neptune", "pod", "processtable",
        "smurf", "teardrop", "udpstorm", "worm",
    ],
    "probe": ["ipsweep", "mscan", "nmap", "portsweep", "saint", "satan"],
    "r2l": [
        "ftp_write", "guess_passwd", "httptunnel", "imap", "multihop", "named",
        "phf", "sendmail", "snmpgetattack", "snmpguess", "spy", "warezclient",
        "warezmaster", "xlock", "xsnoop",
    ],
    "u2r": [
        "buffer_overflow", "loadmodule", "perl", "ps", "rootkit", "sqlattack",
        "xterm",
    ],
}
FAMILY_OF = {"normal": "normal"} | {
    attack: family for family, attacks in ATTACK_FAMILIES.items() for attack in attacks
}

TASKS = ("binary", "family")

TRAIN_FILE = "KDDTrain+.txt"
TEST_FILE = "KDDTest+.txt"

# Pinned to one commit and checked by Git blob hash, so everyone trains on
# exactly the same bytes.
_BASE_URL = (
    "https://raw.githubusercontent.com/Jehuty4949/NSL_KDD/"
    "27bbbdf5c5cccf9970b8b6037a0f19dc09c5a0a9/"
)
_BLOB_HASHES = {
    TRAIN_FILE: "20002897492adc110190a10509aa694f26f7f308",
    TEST_FILE: "b30e89605285a5ccd8cf8fd38dba72906c20d3dd",
}


def git_blob_hash(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def download(data_dir: Path) -> None:
    """Fetch the NSL-KDD train and test files, skipping any that are present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in _BLOB_HASHES.items():
        target = data_dir / name
        if target.exists() and git_blob_hash(target.read_bytes()) == expected:
            print(f"{name}: already downloaded")
            continue
        with urllib.request.urlopen(_BASE_URL + name.replace("+", "%2B"), timeout=60) as r:
            content = r.read()
        if git_blob_hash(content) != expected:
            raise ValueError(f"{name}: checksum mismatch, file not saved")
        target.write_bytes(content)
        print(f"{name}: saved ({len(content) / 1e6:.1f} MB)")


def load(path) -> pd.DataFrame:
    """Read an NSL-KDD file (no header row) from a path or an open file.

    Accepts 41 columns (features only), 42 (plus label) or 43 (plus difficulty).
    """
    name = Path(getattr(path, "name", path)).name
    frame = pd.read_csv(path, header=None)
    if not len(FEATURES) <= frame.shape[1] <= len(COLUMNS):
        raise ValueError(
            f"{name}: expected {len(FEATURES)} to {len(COLUMNS)} columns, "
            f"found {frame.shape[1]}"
        )
    frame.columns = COLUMNS[: frame.shape[1]]

    numbers = frame[NUMERIC].apply(pd.to_numeric, errors="coerce")
    bad = numbers.columns[numbers.isna().any()].tolist()
    if bad:
        raise ValueError(f"{name}: missing or non-numeric values in {', '.join(bad)}")
    frame[NUMERIC] = numbers.astype(float)
    return frame


def targets(labels: pd.Series, task: str) -> pd.Series:
    """Turn attack names into the classes for a task."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}, choose from {', '.join(TASKS)}")
    families = labels.map(FAMILY_OF)
    unknown = sorted(labels[families.isna()].astype(str).unique())
    if unknown:
        raise ValueError(f"unknown labels: {', '.join(unknown)}")
    if task == "family":
        return families
    return families.where(families == "normal", "attack")
