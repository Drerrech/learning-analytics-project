# Predicting at-risk students at day 90 (OULAD)

COSC 329 individual project. Using the first 90 days of a course, predict which students
will fail or withdraw. Data: the
[Open University Learning Analytics Dataset](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad)
(22 course runs, 32,593 student registrations, 10.6M click records).

- **Cut-off:** day 90 (about month 3 of an 8–9 month course). Only data from before day 90
  is used; students who had already withdrawn by then are left out.
- **Label:** at risk = Fail or Withdrawn; not at risk = Pass or Distinction (39.8% at risk).
- **Features (18, 25 columns):** assessment results, website clicks and forum activity
  before day 90, the course, and 7 demographic fields.
- **Models:** Random Forest, XGBoost, Logistic Regression, linear SVM, Gaussian Naive Bayes,
  each trained with SMOTE on the training folds only.
- **Evaluation:** 10-fold stratified cross-validation repeated 25 times with different
  shuffles; precision, recall, F1 and ROC-AUC reported as mean ± std over 250 test folds.

## Setup

Tested with Python 3.14 (needs 3.11+). On macOS, XGBoost also needs OpenMP: `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_data.py      # ~44 MB into data/, no Kaggle login needed
```

If the download fails, get the zip from the Kaggle page above and run
`.venv/bin/python download_data.py --zip <path to zip>`.

On Windows, use `python -m venv .venv` and replace `.venv/bin/python` with
`.venv\Scripts\python` in every command (and `.venv/bin/pip` with `.venv\Scripts\pip`).
All commands are run from the repository folder.

## Running

| What | Command | Time |
|---|---|---|
| Quick check that everything works (1 × 5-fold) | `.venv/bin/python run_experiments.py --quick` | ~15 s |
| Full run (25 × 10-fold) | `.venv/bin/python run_experiments.py` | ~6 min |
| Plots from the full run | `.venv/bin/python make_plots.py` | ~30 s |
| Unit tests | `.venv/bin/python -m unittest discover tests` | ~3 s |
| Train final models | `.venv/bin/python train_final.py` (add `--train-year 2013` for demo models) | ~5 s |
| Flag at-risk students | `.venv/bin/python predict.py --models-dir models/train2013 --course DDD --presentation 2014J` (add `--spread` to list students across the whole risk range) | ~5 s |

Results go to `results/<run>/`. The full run's results and figures are committed in
`results/main/`.

## Results (full run)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.759 ± 0.013 | 0.701 ± 0.014 | 0.728 ± 0.010 | 0.860 ± 0.007 |
| XGBoost | 0.784 ± 0.012 | 0.670 ± 0.014 | 0.723 ± 0.011 | 0.859 ± 0.007 |
| Logistic Regression | 0.733 ± 0.011 | 0.726 ± 0.012 | 0.729 ± 0.009 | 0.857 ± 0.007 |
| SVM (linear) | 0.741 ± 0.012 | 0.715 ± 0.012 | 0.728 ± 0.009 | 0.857 ± 0.007 |
| Naive Bayes | 0.691 ± 0.013 | 0.674 ± 0.014 | 0.682 ± 0.011 | 0.807 ± 0.009 |

Trained on the 2013 courses and tested on all 14,506 students from 2014 (the same models
as `models/train2013/`): ROC-AUC 0.80–0.85, F1 0.67–0.72
(`results/main/train2013_summary.csv`).

![Trained on 2013, tested on 2014: metrics](results/main/figures/train2013_metrics.png)
![Trained on 2013, tested on 2014: confusion matrices](results/main/figures/train2013_confusion_matrices.png)

![Metrics per model](results/main/figures/metrics.png)
![ROC curves](results/main/figures/roc_curves.png)
![Feature importance](results/main/figures/feature_importance.png)

More figures in `results/main/figures/`: ROC-AUC spread across folds, confusion matrices.

### Extra comparisons (`results/comparison.md`)

- **Cut-off day:** ROC-AUC of the best model goes 0.83 (day 60) → 0.86 (day 90) → 0.89
  (day 120). Waiting longer keeps helping, at about +0.03 per extra month.
- **Demographics:** dropping the 7 demographic fields lowers ROC-AUC by only 0.004–0.005
  (consistent across folds, but small); F1 barely changes.

![Cut-off tradeoff](results/comparison_cutoffs.png)

Reproduce: `run_experiments.py --core-only --name core_only`, `--cutoff 60 --name day60`,
`--cutoff 120 --name day120`, then `compare_runs.py`.

## Files

| File | Feature |
|---|---|
| `download_data.py` | Downloads and unpacks the dataset |
| `oulad/data.py` | Loads the 7 CSV tables |
| `oulad/features.py` | Day-90 cut-off, label, and the feature vectors |
| `oulad/models.py` | The 5 classifiers in a scale → SMOTE → model pipeline |
| `oulad/evaluate.py` | Repeated cross-validation, metrics, 2013 → 2014 split, feature importance |
| `oulad/final.py` | Trains, saves and loads the final models |
| `oulad/plots.py` | Figures |
| `build_features.py` | Builds the feature table on its own and prints a summary |
| `run_experiments.py`, `make_plots.py`, `train_final.py`, `predict.py` | Command-line entry points (table above) |
| `compare_runs.py` | Cut-off and demographics comparison across runs |
| `tests/` | Unit tests |
| `results/main/` | Full-run scores (`folds.csv`), summary, 2013 → 2014 scores (`train2013_summary.csv`), importances, figures |

## Testing

Two kinds of testing, each with its own pass criterion.

**1. Unit tests (code correctness).** Criterion: all tests pass
(`.venv/bin/python -m unittest discover tests`). Currently 26 of 26 pass. The test data is
small and hand-made inside the test files, so the tests don't need the dataset.

| File | What it checks |
|---|---|
| `tests/test_features.py` (9) | Clicks and submissions from day 90 onward are ignored; a late submission counts as missed; students who withdrew before day 90 are dropped; labels; assessment scores; demographic encoding; no missing values; students with no clicks |
| `tests/test_evaluate.py` (9) | SMOTE balances only the training data and adds no rows when predicting; every model fits and reaches ROC-AUC > 0.75 on easy synthetic data; CV row counts and metric ranges; each trial uses a different shuffle; the 2013 → 2014 split |
| `tests/test_final.py` (6) | Saved models load with their settings; risk scores lie in 0–1 for every model and are higher for at-risk students; column order doesn't change the scores; a missing model file gives a clear error; `--spread` row selection |
| `tests/test_plots.py` (2) | Out-of-fold scores cover every student; every figure is written |

**2. Model tests (how well it predicts).** Data: the full OULAD dataset (link above),
25,558 students at the day-90 cut-off. Criteria: precision, recall, F1 and ROC-AUC, as mean ±
std over 25 × 10 cross-validation test folds (results table above, `results/main/folds.csv`
has every fold), plus one honest out-of-time test: train on 2013, test on 2014
(`results/main/train2013_summary.csv`). A model is useful if it clearly beats chance
(ROC-AUC 0.5); all five reach 0.80–0.86 in both tests.

## Status and known issues

All planned features are complete. No known bugs. Limitations:

- Model settings are reasonable defaults and were not tuned.
- A student taking two courses can appear in both a training and a test fold (different
  courses, different data).
- `predict.py` on the all-data models scores students they were trained on, which looks
  better than real use; it prints a warning. Use the 2013-only models on 2014 courses.
- The linear SVM has no probabilities; its "risk" is a squashed decision score that ranks
  students correctly but isn't calibrated.
