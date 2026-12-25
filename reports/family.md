# Results: family classification

Selected on validation macro F1: **gradient_boosting**

Trained on 100,778 records, validated on 25,195, tested on 22,544.

| Algorithm | Validation F1 | Test F1 | Test accuracy | Detection rate | False alarms | Known attacks | Novel attacks |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.717 | 0.603 | 78.6% | 77.4% | 8.4% | 89.5% | 48.1% |
| naive_bayes | 0.561 | 0.512 | 67.7% | 85.3% | 14.6% | 88.7% | 77.0% |
| knn | 0.915 | 0.590 | 76.4% | 63.4% | 2.8% | 75.7% | 33.6% |
| decision_tree | 0.905 | 0.548 | 75.6% | 68.0% | 3.4% | 77.2% | 45.7% |
| random_forest | 0.943 | 0.562 | 74.9% | 60.5% | 2.8% | 77.7% | 19.0% |
| gradient_boosting | 0.971 | 0.641 | 78.7% | 67.6% | 2.8% | 82.2% | 32.0% |
