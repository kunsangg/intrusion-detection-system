# Results: hybrid detector

False alarm budget: **2%** of held-out normal training traffic.

## Hidden attack validation (training file only)

Each attack type is removed from training once, then used to test the detector.

| Method | Hidden attack types detected | False alarms |
|---|---|---|
| gradient_boosting (previous) | 41.5% | 0.1% |
| random_forest, calibrated | 81.4% | 2.0% |
| hybrid | 87.1% | 1.9% |

## Test file

| Budget | Accuracy | Macro F1 | Attacks detected | False alarms | Known attacks | Novel attacks | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|---|---|---|---|---|
| 1% | 87.8% | 0.877 | 84.7% | 8.1% | 86.6% | 80.2% | 95.7% | 99.9% | 43.9% | 68.7% |
| 2% | 88.9% | 0.887 | 88.3% | 10.3% | 89.2% | 85.9% | 96.3% | 100.0% | 57.9% | 80.6% |
| 5% | 91.1% | 0.909 | 93.4% | 11.9% | 95.1% | 89.3% | 97.1% | 100.0% | 78.2% | 86.6% |
