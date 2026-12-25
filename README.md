# Intrusion Detection System Using Machine Learning Algorithms

Trains and compares six machine learning algorithms that tell normal network
connections from attacks, using the NSL-KDD benchmark dataset.

Two tasks are supported:

- **binary**: normal or attack
- **family**: normal, DoS, probe, R2L (remote to local) or U2R (user to root)

Algorithms: logistic regression, naive Bayes, k-nearest neighbours, decision
tree, random forest and gradient boosting.

A **hybrid detector** then combines a random forest with a model of normal
traffic, so it can also flag attacks unlike any it was trained on.

## Setup

Needs Python 3.11 or newer. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dashboard,dev]"
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

## Use

```
ids download                          # fetch NSL-KDD into data/ (22.5 MB)
ids train                             # binary task, all algorithms
ids train --task family               # attack families
ids train-hybrid                      # hybrid detector, about a minute
ids predict data/KDDTest+.txt --output predictions.csv
ids adapt normal_traffic.csv          # fit the detector to your own network
ids dashboard                         # open the dashboard in your browser
```

`ids predict` uses the hybrid detector unless you pass another model, such as
`--model models/binary.joblib`. For each record it reports how suspicious it is
and whether the classifier or the anomaly model raised the alert.

Training writes the selected model to `models/` and a comparison table to
`reports/`. `ids predict` reads headerless CSV files in NSL-KDD column order,
with or without the label columns. It does not capture live traffic.

## Dashboard

`ids dashboard` opens at http://localhost:8501. It needs a trained hybrid
detector (`ids train-hybrid`).

- **Traffic**: score the NSL-KDD test file or upload your own, filter by
  protocol and service, and change the false alarm budget to see the effect on
  alerts. Select an alert to see how that connection differs from normal
  traffic. Alerts can be downloaded as CSV.
- **Detector**: switch between the standard and adapted detectors, once you have
  run `ids adapt`.
- **Model results**: how the hybrid compares with the single algorithms, and
  which attacks it still misses.

It analyses saved files, not live traffic. It has no login, so it only accepts
connections from your own computer.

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

## Results

### Hybrid detector

Scores on the 22,544-record test file, against the best single algorithm:

| Model | Accuracy | Macro F1 | Attacks detected | New attack types | False alarms |
|---|---|---|---|---|---|
| Gradient boosting | 81.0% | 0.809 | 68.8% | 44.7% | 2.9% |
| **Hybrid** | **88.9%** | **0.887** | **88.3%** | **85.9%** | 10.3% |

- **It catches far more, with more false alarms.** About 1 in 10 normal test
  records is flagged, up from 1 in 34.
- **The false alarm budget did not hold on the test file.** The detector is set
  to flag 2% of normal traffic, and does so on held-out training data. Normal
  traffic in the test file looks different, so the real rate was 10.3%. Adapting
  the detector fixes this (see below).
- **Some attacks still get through.** R2L detection rose from 10.5% to 57.9%,
  and password guessing from 0% to 28.4%. It misses nearly all `snmpgetattack`
  and `mailbomb` records.

How it was chosen: attack types were hidden from training in turn, and methods
were compared on how many hidden types they still caught. That used the training
file only. The design and the 2% budget were fixed before scoring on the test
file. The idea of targeting login-style attacks did come from the earlier test
results, so the test file is not completely untouched.

`--false-alarm-budget` changes the trade-off. See the
[full results](reports/hybrid.md) for 1%, 2% and 5%.

### Adapting to your network

The extra false alarms come from normal traffic that looks unlike the training
data. Changing the detector's design barely helped. Showing it some local
traffic did.

`ids adapt FILE` retrains the detector with a sample of normal traffic from your
network: half to learn from, half to set the threshold. Use about 2,000 records
(at least 500), and make sure there are no attacks in it, because the detector
would learn to ignore them.

Results with 2,000 normal test records used to adapt, and left out of the scores
(mean of five random samples):

| Detector | Budget | False alarms | Attacks detected |
|---|---|---|---|
| Standard | 0.1% | 6.8% | 67.6% |
| Standard | 2% | 10.4% | 88.3% |
| **Adapted** | **2%** | **2.1%** | 71.1% |
| **Adapted** | **5%** | **5.1%** | **87.2%** |
| Adapted | 10% | 10.1% | 94.4% |

- **The budget now holds.** False alarms land close to the chosen limit.
- **Fewer false alarms still cost some detection.** At 2%, the adapted detector
  misses more attacks than the standard one. At 5% it halves false alarms and
  detects about as many. Set this with `--false-alarm-budget`.
- **Results depend on the sample.** At 2%, detection ranged from 67% to 77%
  across the five samples.
- These scores use labelled normal records from the test file, so they are not
  comparable with published NSL-KDD results.

The method and its 2% default were chosen on the training file, by hiding kinds
of normal traffic as well as attack types. See the
[full results](reports/adapted.md). To reproduce them and try the demo:

```
ids evaluate-adapt                    # about 80 seconds
ids adapt data/demo_local_normal.csv
ids dashboard
```

### Comparison of single algorithms

Gradient boosting had the best validation score on both tasks. Scores on the
22,544-record test file:

| Task | Accuracy | Macro F1 | Attacks detected | False alarms |
|---|---|---|---|---|
| binary | 81.0% | 0.809 | 68.8% | 2.9% |
| family | 78.7% | 0.641 | 67.6% | 2.8% |

Full comparisons: [binary](reports/binary.md) and [family](reports/family.md).

What the binary results show:

- **Validation scores are misleading here.** Macro F1 was 0.999 on validation
  and 0.809 on the test file, whose mix of attacks is different.
- **New attacks are harder.** The model caught 78.7% of attack types it had
  trained on and 44.7% of those it had not.
- **Attacks that look like normal logins get through.** It caught 87.1% of DoS
  and 82.8% of probe records, but only 10.5% of R2L and 20.9% of U2R. It missed
  all 1,231 password-guessing records, although that attack is in the training
  file.
- **The selected model is not the top test scorer.** The decision tree reached
  0.815 on the test file. Switching to it for that reason would mean choosing on
  the test set.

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
