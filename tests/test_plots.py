"""Smoke tests: every figure function writes a non-empty PNG."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from oulad import plots
from oulad.evaluate import out_of_fold_scores, repeated_cv, summarize
from tests.test_evaluate import imbalanced_data

MODELS = ["Logistic Regression", "Naive Bayes"]


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = imbalanced_data()
        cls.folds = repeated_cv(X, y, n_trials=2, n_folds=3, models=MODELS, log=lambda *_: None)
        cls.oof = out_of_fold_scores(X, y, n_folds=3, models=MODELS)
        cls.y = y
        cls.importance = pd.DataFrame({"Random Forest": [0.6, 0.3, 0.1],
                                       "XGBoost": [0.5, 0.4, 0.1]}, index=["a", "b", "c"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def assertPng(self, path):
        self.assertTrue(path.exists())
        self.assertGreater(path.stat().st_size, 1000)

    def by_cutoff(self):
        rows = {name: {"roc_auc": 0.8, "f1": 0.7} for name in plots.MODEL_NAMES}
        base = pd.DataFrame(rows).T
        return {60: base - 0.02, 90: base, 120: base + 0.02}

    def test_out_of_fold_scores_cover_every_row(self):
        self.assertEqual(len(self.oof), len(self.y))
        for m in MODELS:
            self.assertTrue(self.oof[f"{m}|pred"].isin([0, 1]).all())

    def test_all_figures(self):
        cases = {
            "metrics.png": lambda p: plots.metric_bars(summarize(self.folds), p),
            "metrics_no_std.png": lambda p: plots.metric_bars(
                summarize(self.folds).xs("mean", axis=1, level=1), p, title="one split"),
            "spread.png": lambda p: plots.fold_spread(self.folds, p),
            "roc.png": lambda p: plots.roc_curves(self.oof, p),
            "cm.png": lambda p: plots.confusion_matrices(self.oof, p),
            "importance.png": lambda p: plots.feature_importance(self.importance, p, top=3),
            "cutoffs.png": lambda p: plots.cutoff_tradeoff(self.by_cutoff(), p),
        }
        for name, draw in cases.items():
            with self.subTest(figure=name):
                draw(self.dir / name)
                self.assertPng(self.dir / name)


if __name__ == "__main__":
    unittest.main()
