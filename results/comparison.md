# Comparison runs

## Cut-off day (core + demographics)

| Cut-off | Students still enrolled | At risk |
|---|---|---|
| Day 60 | 26,353 | 41.6% |
| Day 90 | 25,558 | 39.8% |
| Day 120 | 24,775 | 37.9% |

### ROC-AUC (mean over 250 folds)

| | day 60 | day 90 | day 120 | 60 → 90 | 90 → 120 |
|---|---|---|---|---|---|
| Random Forest | 0.829 | 0.860 | 0.893 | 0.031 | 0.033 |
| XGBoost | 0.831 | 0.859 | 0.892 | 0.028 | 0.034 |
| Logistic Regression | 0.827 | 0.857 | 0.888 | 0.031 | 0.030 |
| SVM (linear) | 0.826 | 0.857 | 0.887 | 0.031 | 0.030 |
| Naive Bayes | 0.751 | 0.807 | 0.841 | 0.056 | 0.033 |

### F1 (mean over 250 folds)

| | day 60 | day 90 | day 120 | 60 → 90 | 90 → 120 |
|---|---|---|---|---|---|
| Random Forest | 0.704 | 0.728 | 0.766 | 0.025 | 0.037 |
| XGBoost | 0.699 | 0.723 | 0.761 | 0.023 | 0.038 |
| Logistic Regression | 0.703 | 0.729 | 0.757 | 0.026 | 0.028 |
| SVM (linear) | 0.700 | 0.728 | 0.757 | 0.027 | 0.029 |
| Naive Bayes | 0.638 | 0.682 | 0.719 | 0.044 | 0.037 |

## Core only vs core + demographics (day 90)

ROC-AUC:

| | core + demographics | core only |
|---|---|---|
| Random Forest | 0.860 | 0.855 |
| XGBoost | 0.859 | 0.855 |
| Logistic Regression | 0.857 | 0.854 |
| SVM (linear) | 0.857 | 0.853 |
| Naive Bayes | 0.807 | 0.807 |

Paired ROC-AUC difference, (core + demographics) − (core only), same 250 folds:

| | mean diff | std diff | folds where a > b |
|---|---|---|---|
| Random Forest | +0.0051 | +0.0021 | 99% |
| XGBoost | +0.0036 | +0.0026 | 91% |
| Logistic Regression | +0.0036 | +0.0016 | 100% |
| SVM (linear) | +0.0037 | +0.0016 | 99% |
| Naive Bayes | +0.0006 | +0.0031 | 62% |

Paired F1 difference, (core + demographics) − (core only), same 250 folds:

| | mean diff | std diff | folds where a > b |
|---|---|---|---|
| Random Forest | +0.0042 | +0.0053 | 75% |
| XGBoost | +0.0001 | +0.0061 | 50% |
| Logistic Regression | +0.0042 | +0.0048 | 80% |
| SVM (linear) | +0.0034 | +0.0050 | 77% |
| Naive Bayes | +0.0026 | +0.0054 | 69% |

