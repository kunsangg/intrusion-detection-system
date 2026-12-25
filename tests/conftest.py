"""Generated sample traffic in NSL-KDD format, so tests need no download."""

import numpy as np
import pandas as pd
import pytest

from intrusion_detection import data

# label -> (protocol, service, flag, src_bytes, count, serror_rate, num_failed_logins, root_shell)
PROFILES = {
    "normal": ("tcp", "http", "SF", 250, 5, 0.0, 0, 0),
    "neptune": ("tcp", "private", "S0", 0, 200, 1.0, 0, 0),
    "satan": ("tcp", "other", "REJ", 1, 120, 0.1, 0, 0),
    "guess_passwd": ("tcp", "telnet", "RSTO", 125, 1, 0.0, 4, 0),
    "rootkit": ("tcp", "ftp_data", "SF", 900, 1, 0.0, 0, 1),
    "apache2": ("tcp", "http", "S0", 50, 180, 0.9, 0, 0),
}


def make_traffic(counts, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for label, count in counts.items():
        protocol, service, flag, src, conns, serror, failed, root = PROFILES[label]
        for _ in range(count):
            row = dict.fromkeys(data.FEATURES, 0)
            row |= {
                "protocol_type": protocol, "service": service, "flag": flag,
                "src_bytes": int(rng.poisson(src)), "count": int(rng.poisson(conns)),
                "serror_rate": serror, "num_failed_logins": failed, "root_shell": root,
                "label": label, "difficulty": 20,
            }
            rows.append(row)
    return pd.DataFrame(rows, columns=data.COLUMNS).sample(frac=1, random_state=seed)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    train = {"normal": 200, "neptune": 100, "satan": 60, "guess_passwd": 30, "rootkit": 20}
    test = {"normal": 60, "neptune": 30, "satan": 20, "guess_passwd": 10, "rootkit": 5, "apache2": 15}
    make_traffic(train, 1).to_csv(folder / data.TRAIN_FILE, header=False, index=False)
    make_traffic(test, 2).to_csv(folder / data.TEST_FILE, header=False, index=False)
    return folder
