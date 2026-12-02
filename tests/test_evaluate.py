"""Unit tests for the model pipelines and the evaluation protocol."""

import unittest

import numpy as np
import pandas as pd

from oulad.evaluate import (METRICS, format_summary, repeated_cv, score_model,
                            scores_from_predictions, summarize, train2013_predictions,
                            train2013_scores)
from oulad.models import MODEL_NAMES, make_pipeline


def imbalanced_data(n=400, seed=0):
    """Two informative features, 25% positives."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    X = rng.normal(size=(n, 3))
    X[:, 0] += 1.5 * y
    X[:, 1] -= 1.0 * y
    return pd.DataFrame(X, columns=["a", "b", "c"]), pd.Series(y)


class PipelineTests(unittest.TestCase):
    def test_smote_balances_training_data(self):
        X, y = imbalanced_data()
        pipe = make_pipeline("Naive Bayes", seed=0).fit(X.to_numpy(), y.to_numpy())
        counts = pipe[-1].class_count_
        self.assertEqual(counts[0], counts[1])  # the model was fit on balanced data
        self.assertEqual(counts[0], (y == 0).sum())  # majority class untouched

    def test_smote_not_applied_when_predicting(self):
        X, y = imbalanced_data()
        pipe = make_pipeline("Naive Bayes", seed=0).fit(X.to_numpy()[:300], y.to_numpy()[:300])
        test = X.to_numpy()[300:]
        self.assertEqual(len(pipe.predict(test)), len(test))  # no synthetic rows added

    def test_no_smote_option(self):
        X, y = imbalanced_data()
        pipe = make_pipeline("Naive Bayes", seed=0, smote=False).fit(X.to_numpy(), y.to_numpy())
        self.assertEqual(pipe[-1].class_count_[1], y.sum())

    def test_all_models_fit_and_beat_chance(self):
        X, y = imbalanced_data(n=600)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                results = repeated_cv(X, y, n_trials=1, n_folds=3, models=[name], log=lambda *_: None)
                self.assertGreater(results["roc_auc"].mean(), 0.75)


class ProtocolTests(unittest.TestCase):
    def test_row_count_and_metrics(self):
        X, y = imbalanced_data()
        models = ["Logistic Regression", "Naive Bayes"]
        results = repeated_cv(X, y, n_trials=3, n_folds=4, models=models, log=lambda *_: None)
        self.assertEqual(len(results), 3 * 4 * 2)
        for m in METRICS:
            self.assertTrue(results[m].between(0, 1).all())

    def test_trials_use_different_shuffles(self):
        X, y = imbalanced_data()
        results = repeated_cv(X, y, n_trials=2, n_folds=4, models=["Logistic Regression"],
                              log=lambda *_: None)
        by_trial = results.groupby("trial")["roc_auc"].apply(list)
        self.assertNotEqual(by_trial[0], by_trial[1])

    def test_summary_table(self):
        X, y = imbalanced_data()
        results = repeated_cv(X, y, n_trials=2, n_folds=3, models=["Naive Bayes"],
                              log=lambda *_: None)
        summary = summarize(results)
        self.assertAlmostEqual(summary.loc["Naive Bayes", ("f1", "mean")], results["f1"].mean())
        self.assertIn("| Naive Bayes |", format_summary(summary))

    def test_train2013_split_by_year(self):
        X, y = imbalanced_data()
        meta = pd.DataFrame({"code_presentation": ["2013J"] * 250 + ["2014B"] * 150})
        out = train2013_scores(X, y, meta, models=["Naive Bayes"])
        self.assertEqual((out.attrs["n_train"], out.attrs["n_test"]), (250, 150))

    def test_train2013_scores_match_fitted_model(self):
        X, y = imbalanced_data()
        meta = pd.DataFrame({"code_presentation": ["2013J"] * 250 + ["2014B"] * 150})
        models = ["Logistic Regression", "SVM (linear)"]
        preds = train2013_predictions(X, y, meta, models=models)
        self.assertEqual(len(preds), 150)
        self.assertTrue((preds["y"].to_numpy() == y.to_numpy()[250:]).all())
        scores = scores_from_predictions(preds)
        for name in models:
            pipe = make_pipeline(name, seed=0).fit(X.to_numpy()[:250], y.to_numpy()[:250])
            direct = score_model(pipe, X.to_numpy()[250:], y.to_numpy()[250:])
            for m in METRICS:
                self.assertAlmostEqual(scores.loc[name, m], direct[m])


if __name__ == "__main__":
    unittest.main()
