# Intrusion Detection System Using Machine Learning Algorithms

Trains and compares six machine learning algorithms that tell normal network
connections from attacks, using the NSL-KDD benchmark dataset.

Two tasks are supported:

- **binary**: normal or attack
- **family**: normal, DoS, probe, R2L (remote to local) or U2R (user to root)

Algorithms: logistic regression, naive Bayes, k-nearest neighbours, decision
tree, random forest and gradient boosting.

## Setup

Needs Python 3.11 or newer. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

## Use

```
ids download                          # fetch NSL-KDD into data/ (22.5 MB)
ids train                             # binary task, all algorithms
ids train --task family               # attack families
ids predict data/KDDTest+.txt --output predictions.csv
```

Training writes the selected model to `models/` and a comparison table to
`reports/`. `ids predict` reads headerless CSV files in NSL-KDD column order,
with or without the label columns. It does not capture live traffic.

## How models are compared

1. 20% of the training file is held out for validation.
2. Each algorithm is trained on the other 80%.
3. The one with the best validation macro F1 is selected and saved.
4. All of them are scored on the separate test file, which plays no part in the
   selection.

Macro F1 weights every class equally, which matters because U2R and R2L attacks
are rare. Reports also give:

- **Detection rate**: share of attacks that were flagged
- **False alarm rate**: share of normal traffic that was flagged
- **Known and novel attacks**: detection rate for attack types that appear in
  the training file, and for those that appear only in the test file

Expect test scores to be clearly lower than validation scores. The test file
deliberately contains attack types that are missing from the training file.

## Limitations

- NSL-KDD derives from 1998 traffic. Good scores here do not show that a model
  would protect a modern network.
- Saved models are joblib files, which can run code when opened. Only load
  models you trained yourself.

## Tests

```
pytest
```

Tests use small generated samples, so they run without the dataset.

## Dataset

NSL-KDD: M. Tavallaee, E. Bagheri, W. Lu and A. Ghorbani, "A Detailed Analysis
of the KDD CUP 99 Data Set", IEEE CISDA, 2009. The data is not included in this
repository. `ids download` fetches it from a GitHub mirror and checks each file
against a pinned hash.
