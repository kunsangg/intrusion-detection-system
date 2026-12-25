# Intrusion Detection System Using Machine Learning Algorithms

A system that looks at network connections and decides whether each one is normal
or an attack. It compares six machine learning algorithms, combines the best
ideas into a hybrid detector that also catches attacks it has never seen, and
shows the alerts in a dashboard.

![The dashboard, showing alerts by service and attacks caught by type](docs/dashboard.png)

**In short**

- A single algorithm caught **69%** of attacks in the test file.
- The hybrid detector catches **88%**, but flags about 10% of normal traffic.
- Adapted to the network it protects, it catches **87%** and flags only **5%** of
  normal traffic.

## The problem

Traditional intrusion detection compares traffic with a list of known attacks. It
works well until someone uses an attack that is not on the list.

Machine learning can help in two ways: by learning what attacks look like, and by
learning what normal traffic looks like, so that anything unusual stands out. This
project does both, and measures how well each works.

A good detector has to balance two things:

- **Attacks detected**: the share of attacks it flags. Higher is better.
- **False alarms**: the share of normal traffic it flags by mistake. Lower is
  better, because people stop trusting a system that keeps crying wolf.

Catching more attacks usually means more false alarms. Most of the work here is
about getting a better deal between the two.

## How it works

```mermaid
flowchart LR
    A[Network connection<br>41 measurements] --> B[Classifier<br>Looks like a known attack?]
    A --> C[Anomaly model<br>Unlike normal traffic?]
    B --> D{More suspicious than<br>the limit allows?}
    C --> D
    D -->|Either says yes| E[Alert]
    D -->|Both say no| F[Normal]
```

Think of two security guards at a door.

1. **The classifier** has studied photos of known criminals. It is a random forest,
   trained on labelled examples of attacks and normal traffic. It recognises
   attacks like the ones it has studied.
2. **The anomaly model** has never seen a criminal, but knows the regulars very
   well. It is a Gaussian mixture model, trained only on normal traffic. It notices
   anyone who does not fit in.

If either guard finds a connection suspicious enough, the system raises an alert.
"Suspicious enough" is set by the **false alarm budget**: the share of normal
traffic you are willing to have flagged by mistake.

## How the project developed

### Step 1: compare six algorithms

Each algorithm was trained on the same data, then scored on a separate test file.

| Algorithm | Accuracy | Attacks detected | New attack types | False alarms |
|---|---|---|---|---|
| Logistic regression | 75.4% | 62.6% | 41.0% | 7.7% |
| Naive Bayes | 79.1% | 69.2% | 63.6% | 7.9% |
| K-nearest neighbours | 78.0% | 63.5% | 33.4% | 2.8% |
| Decision tree | 81.5% | 69.9% | 50.0% | 3.1% |
| Random forest | 76.9% | 61.5% | 24.3% | 2.7% |
| **Gradient boosting** (selected) | 81.0% | 68.8% | 44.7% | 2.9% |

"New attack types" are attacks that appear in the test file but not in the training
file. Every algorithm struggled with them. Gradient boosting also labelled all 1,231
password-guessing records as normal.

It was selected because it scored best on validation data. The decision tree did
slightly better on the test file, but choosing a model by its test score would make
that score unreliable.

### Step 2: build the hybrid detector

| | Gradient boosting | Hybrid |
|---|---|---|
| Accuracy | 81.0% | **88.9%** |
| Attacks detected | 68.8% | **88.3%** |
| New attack types detected | 44.7% | **85.9%** |
| False alarms | **2.9%** | 10.3% |

It catches far more, but false alarms went up. The budget was 2%, yet 10.3% of
normal test traffic was flagged. The cause: normal traffic in the test file looks
different from normal traffic in the training file, like a guard moved to a new
building where every regular is a stranger.

### Step 3: cut the false alarms

Changing the detector's design barely helped. What worked was showing it a sample
of normal traffic from the new network: half to learn from, half to set the limit.

| Detector | Budget | False alarms | Attacks detected |
|---|---|---|---|
| Hybrid | 2% | 10.4% | 88.3% |
| Adapted hybrid | 2% | 2.1% | 71.1% |
| **Adapted hybrid** | **5%** | **5.1%** | **87.2%** |
| Adapted hybrid | 10% | 10.1% | 94.4% |

False alarms now stay close to the budget. At 5% the adapted detector halves them
and detects about as many attacks. At 2% it is quieter but misses more.

These scores are the mean of five random samples of 2,000 normal test records. Those
records are left out of the scores, which is why the hybrid's false alarms differ
slightly from step 2. Results depend on the sample: at a 2% budget, detection ranged
from 67% to 77%.

Full reports: [six algorithms](reports/binary.md),
[attack families](reports/family.md), [hybrid](reports/hybrid.md) and
[adapted](reports/adapted.md).

## Try it

You need Python 3.11 or newer. On Windows PowerShell:

```powershell
git clone https://github.com/kunsangg/intrusion-detection-system.git
cd intrusion-detection-system
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dashboard,dev]"
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

Then download the data, train the detectors and open the dashboard:

```
ids download
ids train
ids train-hybrid
ids evaluate-adapt
ids adapt data/demo_local_normal.csv
ids dashboard
```

Training takes a few minutes in total. The dashboard opens at
http://localhost:8501.

## The dashboard

- **Traffic** shows how many connections were flagged, which services they used and
  which types of attack were caught. Filter by protocol or service, or upload your
  own file.
- **False alarm budget** is a slider. Move it to see the trade-off between catching
  attacks and raising false alarms.
- **Alerts** lists every flagged connection and which model flagged it. Select one
  to see how it differs from normal traffic.
- **Detector** switches between the standard and adapted detectors.
- **Model results** compares all the models and shows which attacks still get
  through.

![The model results page, comparing the detectors](docs/results.png)

It has no login, so it only accepts connections from your own computer.

## Commands

| Command | What it does |
|---|---|
| `ids download` | Downloads the NSL-KDD dataset (22.5 MB) into `data/` |
| `ids train` | Trains and compares the six algorithms |
| `ids train --task family` | The same, but names the type of attack |
| `ids train-hybrid` | Trains the hybrid detector |
| `ids adapt FILE` | Adapts the hybrid to your network, using a file of normal traffic |
| `ids evaluate-adapt` | Measures what adapting is worth, and creates demo files |
| `ids predict FILE` | Classifies the connections in a file |
| `ids dashboard` | Opens the dashboard |

Add `--help` to any command for its options. `train-hybrid` and `adapt` accept
`--false-alarm-budget`, which is 0.02 (2%) unless you change it. `predict` uses the
standard hybrid unless you pass `--model models/adapted.joblib`.

Input files need the 41 NSL-KDD columns in order, with no header row. Label columns
are optional.

For `ids adapt`, use about 2,000 records (at least 500). **They must not contain
attacks**, or the detector will learn to ignore them.

## The data

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) is a standard benchmark for
intrusion detection. Each record describes one connection with 41 measurements, such
as its duration, bytes sent and failed logins, plus a label.

| Type | Meaning | Example | Training | Test |
|---|---|---|---|---|
| Normal | Ordinary traffic | Browsing a website | 67,343 | 9,711 |
| DoS | Flooding a service until it stops working | `neptune` | 45,927 | 7,460 |
| Probe | Scanning for weaknesses | `nmap` | 11,656 | 2,421 |
| R2L | Getting in from outside, such as by guessing a password | `guess_passwd` | 995 | 2,885 |
| U2R | An ordinary user gaining administrator rights | `rootkit` | 52 | 67 |

The test file contains 17 attack types that are not in the training file, which makes
it a fair test of how a detector handles something new.

## How it was tested fairly

It is easy to get impressive but misleading scores. On held-out training data,
gradient boosting reached a macro F1 score of 0.999. On the test file it was 0.809.

- **Decisions used training data only.** To choose the hybrid's design, whole attack
  types were hidden from training, to see which methods still caught them. To choose
  how to adapt, kinds of normal traffic were hidden too.
- **The test file was for scoring.** Designs and default budgets were fixed first.
- **One exception.** The idea of targeting login-style attacks came from the step 1
  test results, so the test file was not completely untouched.
- **Adapted scores are a different kind of test.** They use labelled normal records
  from the test file, so do not compare them with published NSL-KDD results.

## Limitations

- **The data is old.** NSL-KDD comes from 1998 traffic. Good scores here do not show
  that the system would protect a modern network.
- **It reads saved files.** It does not capture live traffic.
- **Some attacks still get through.** The hybrid caught 28% of password-guessing
  records and almost none of the `snmpgetattack` and `mailbomb` records.
- **Only load models you trained yourself.** Saved models can run code when opened.

## Project structure

```
src/intrusion_detection/
  data.py        downloads, reads and labels the data
  models.py      the six algorithms and their preprocessing
  train.py       trains, compares and scores the algorithms
  hybrid.py      the hybrid detector
  adapt.py       adapts the hybrid to a new network
  predict.py     classifies a file with a saved model
  dashboard.py   the dashboard
  cli.py         the ids command
tests/           automated tests, which need no download
reports/         results from the last training run
```

Run the tests with `pytest`.

## Reference

M. Tavallaee, E. Bagheri, W. Lu and A. Ghorbani, "A Detailed Analysis of the KDD CUP
99 Data Set", IEEE Symposium on Computational Intelligence for Security and Defense
Applications, 2009. The dataset is not included in this repository. `ids download`
fetches it from a GitHub mirror and checks each file against a known fingerprint.
