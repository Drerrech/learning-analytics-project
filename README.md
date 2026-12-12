# Predicting at-risk students at day 90 (OULAD)

COSC 329 individual project. Using the first 90 days of a course, predict which students
will fail or withdraw.

Data: the Open University Learning Analytics Dataset (22 course runs, 32,593 student
registrations, 10.6M click records):
https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad

- Cut-off: day 90 (about month 3 of an 8-9 month course). Only data from before day 90 is
  used. Students who had already withdrawn by then are left out.
- Label: at risk = Fail or Withdrawn, not at risk = Pass or Distinction (39.8% at risk).
- Features (18, as 25 columns): assessment results, website clicks and forum activity
  before day 90, the course, and 7 demographic fields.
- Models: Random Forest, XGBoost, Logistic Regression, linear SVM and Gaussian Naive Bayes,
  each trained with SMOTE on the training folds only.
- Evaluation: 10-fold stratified cross-validation repeated 25 times with different
  shuffles. Precision, recall, F1 and ROC-AUC are reported as mean +- std over the 250
  test folds.


## Setup

Tested with Python 3.14 (needs 3.11 or newer). On macOS, XGBoost also needs OpenMP:
brew install libomp

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python download_data.py

The download is about 44 MB, goes into data/, and needs no Kaggle login. If it fails,
download the zip from the Kaggle page above and run:

    .venv/bin/python download_data.py --zip <path to zip>

Run all commands from the repository folder. On Windows, create the environment with
"python -m venv .venv" and write .venv\Scripts\python instead of .venv/bin/python
(and .venv\Scripts\pip instead of .venv/bin/pip).


## Running

Quick check that everything works (1 x 5-fold, about 15 s):

    .venv/bin/python run_experiments.py --quick

Full run (25 x 10-fold, about 6 min):

    .venv/bin/python run_experiments.py

Plots from the full run (about 30 s):

    .venv/bin/python make_plots.py

Unit tests (about 3 s):

    .venv/bin/python -m unittest discover tests

Train the final models (about 5 s). Without options they are trained on all students and
saved in models/. With --train-year 2013 they are trained on 2013 only and saved in
models/train2013/, so they can be tried on the 2014 courses they have never seen:

    .venv/bin/python train_final.py --train-year 2013

Flag at-risk students in one course run. Add --spread to list students from across the
whole risk range instead of only the highest risks:

    .venv/bin/python predict.py --models-dir models/train2013 --course DDD --presentation 2014J

Results go to a folder under results/, named after the run. The full run's results and figures are committed in
results/main/.


## Results (full run, mean +- std over 250 folds)

    Model                Precision      Recall         F1             ROC-AUC
    Random Forest        0.759 +-0.013  0.701 +-0.014  0.728 +-0.010  0.860 +-0.007
    XGBoost              0.784 +-0.012  0.670 +-0.014  0.723 +-0.011  0.859 +-0.007
    Logistic Regression  0.733 +-0.011  0.726 +-0.012  0.729 +-0.009  0.857 +-0.007
    SVM (linear)         0.741 +-0.012  0.715 +-0.012  0.728 +-0.009  0.857 +-0.007
    Naive Bayes          0.691 +-0.013  0.674 +-0.014  0.682 +-0.011  0.807 +-0.009

Trained on the 2013 courses and tested on all 14,506 students from 2014 (the same models
as models/train2013/): ROC-AUC 0.80-0.85, F1 0.67-0.72. See
results/main/train2013_summary.csv.

Figures are in results/main/figures/:
- metrics.png: the four metrics per model, with error bars
- roc_curves.png, roc_auc_spread.png: ROC curves, and ROC-AUC across the 250 folds
- confusion_matrices.png
- feature_importance.png
- train2013_metrics.png, train2013_confusion_matrices.png: trained on 2013, tested on 2014

Extra comparisons (results/comparison.md and results/comparison_cutoffs.png):
- Cut-off day: ROC-AUC of the best model goes 0.83 (day 60), 0.86 (day 90), 0.89
  (day 120). Waiting longer keeps helping, at about +0.03 per extra month.
- Demographics: dropping the 7 demographic fields lowers ROC-AUC by only 0.004-0.005
  (consistent across folds, but small). F1 barely changes.

To reproduce them, run run_experiments.py three more times with
"--core-only --name core_only", "--cutoff 60 --name day60" and "--cutoff 120 --name day120",
then run compare_runs.py.


## Files

- download_data.py: downloads and unpacks the dataset
- oulad/data.py: loads the 7 CSV tables
- oulad/features.py: the day-90 cut-off, the label, and the feature vectors
- oulad/models.py: the 5 classifiers, each in a scale -> SMOTE -> model pipeline
- oulad/evaluate.py: repeated cross-validation, metrics, the 2013 -> 2014 test, feature
  importance
- oulad/final.py: trains, saves and loads the final models
- oulad/plots.py: figures
- build_features.py: builds the feature table on its own and prints a summary
- run_experiments.py, make_plots.py, train_final.py, predict.py: the commands above
- compare_runs.py: cut-off and demographics comparison across runs
- tests/: unit tests
- results/main/: full-run scores for every fold (folds.csv), summary, 2013 -> 2014 scores
  (train2013_summary.csv), feature importances, figures


## Testing

There are two kinds of testing, each with its own pass criterion.

1. Unit tests check that the code is correct. Criterion: all tests pass (command above).
Currently 26 of 26 pass. The test data is small and made up inside the test files, so the
tests don't need the dataset.

- tests/test_features.py (9 tests): clicks and submissions from day 90 onward are ignored;
  a late submission counts as missed; students who withdrew before day 90 are dropped;
  labels; assessment scores; demographic encoding; no missing values; students with no
  clicks.
- tests/test_evaluate.py (9 tests): SMOTE balances only the training data and adds no rows
  when predicting; every model fits and reaches ROC-AUC above 0.75 on easy synthetic data;
  CV row counts and metric ranges; each trial uses a different shuffle; the 2013 -> 2014
  split.
- tests/test_final.py (6 tests): saved models load with their settings; risk scores are
  between 0 and 1 for every model and higher for at-risk students; column order doesn't
  change the scores; a missing model file gives a clear error; the --spread selection.
- tests/test_plots.py (2 tests): out-of-fold scores cover every student; every figure is
  written.

2. Model tests check how well the models predict. Data: the full OULAD dataset (link
above), 25,558 students at the day-90 cut-off. Criteria: precision, recall, F1 and ROC-AUC
as mean +- std over the 25 x 10 cross-validation test folds (results above; folds.csv has
every fold), plus one out-of-time test: train on 2013, test on 2014. A model is useful if
it clearly beats chance (ROC-AUC 0.5). All five reach 0.80-0.86 in both tests.


## Status and known issues

All planned features are complete. No known bugs. Limitations:

- Model settings are reasonable defaults and were not tuned.
- A student taking two courses can appear in both a training and a test fold (different
  courses, different data).
- predict.py with the all-data models scores students they were trained on, which looks
  better than real use; it prints a warning. Use the 2013-only models on 2014 courses.
- The linear SVM has no probabilities. Its "risk" is a squashed decision score that ranks
  students correctly but isn't calibrated.
