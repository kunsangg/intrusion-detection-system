# Results: binary classification

Selected on validation macro F1: **gradient_boosting**

Trained on 100,778 records, validated on 25,195, tested on 22,544.

| Algorithm | Validation F1 | Test F1 | Test accuracy | Detection rate | False alarms | Known attacks | Novel attacks |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.976 | 0.753 | 75.4% | 62.6% | 7.7% | 71.5% | 41.0% |
| naive_bayes | 0.940 | 0.791 | 79.1% | 69.2% | 7.9% | 71.5% | 63.6% |
| knn | 0.998 | 0.779 | 78.0% | 63.5% | 2.8% | 76.0% | 33.4% |
| decision_tree | 0.998 | 0.815 | 81.5% | 69.9% | 3.1% | 78.1% | 50.0% |
| random_forest | 0.999 | 0.768 | 76.9% | 61.5% | 2.7% | 76.8% | 24.3% |
| gradient_boosting | 0.999 | 0.809 | 81.0% | 68.8% | 2.9% | 78.7% | 44.7% |
