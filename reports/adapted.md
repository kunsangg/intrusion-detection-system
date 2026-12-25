# Results: adapting to a new network

Both detectors have a false alarm budget of 2%. The adapted one was also given 2,000 normal records from the new network.

## Simulated new network (training file only)

Some attack types and some kinds of normal traffic are hidden from training.

| Detector | False alarms | Hidden attack types detected |
|---|---|---|
| standard | 11.5% | 84.7% |
| adapted | 2.2% | 75.0% |

## Test file as the new network

2,000 random normal test records are used to adapt and are left out of the scores of both detectors. Mean of 5 random samples, with the lowest and highest in brackets.

| Measure | Standard | Adapted |
|---|---|---|
| Accuracy | 88.8% (88.7% to 88.8%) | 81.2% (78.8% to 84.4%) |
| Macro F1 | 0.882 (0.881 to 0.883) | 0.810 (0.787 to 0.842) |
| False alarms | 10.4% (10.3% to 10.7%) | 2.1% (1.7% to 2.6%) |
| Attacks detected | 88.3% (88.3% to 88.3%) | 71.1% (67.2% to 76.5%) |
| Novel attacks | 85.9% (85.9% to 85.9%) | 49.5% (35.7% to 63.7%) |
| DoS | 96.3% (96.3% to 96.3%) | 87.3% (82.5% to 94.2%) |
| Probe | 100.0% (100.0% to 100.0%) | 74.8% (64.6% to 83.1%) |
| R2L | 57.9% (57.9% to 57.9%) | 26.6% (14.2% to 36.8%) |
| U2R | 80.6% (80.6% to 80.6%) | 54.0% (43.3% to 71.6%) |

## Trade-off on the test file

Mean over the same samples, at different false alarm budgets.

| Budget | Standard: false alarms | Standard: detected | Adapted: false alarms | Adapted: detected |
|---|---|---|---|---|
| 0.10% | 6.8% | 67.6% | 0.0% | 8.5% |
| 0.25% | 7.1% | 72.5% | 0.5% | 49.5% |
| 0.50% | 7.5% | 77.9% | 0.7% | 53.0% |
| 1.00% | 8.2% | 84.7% | 1.1% | 61.8% |
| 2.00% | 10.4% | 88.3% | 2.1% | 71.1% |
| 5.00% | 12.1% | 93.4% | 5.1% | 87.2% |
| 10.00% | 14.2% | 97.7% | 10.1% | 94.4% |
