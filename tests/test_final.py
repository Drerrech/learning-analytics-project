"""Unit tests for saving, loading and scoring the final models."""

import tempfile
import unittest

import numpy as np
import pandas as pd

from oulad.final import load_model, risk_scores, spread_rows, train_and_save
from oulad.models import MODEL_NAMES
from tests.test_evaluate import imbalanced_data


class FinalModelTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = imbalanced_data()
        self.meta = pd.DataFrame({"code_presentation": ["2013B"] * 200 + ["2013J"] * 200})
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_load_round_trip(self):
        train_and_save(self.X, self.y, self.meta, cutoff=90, models=["Naive Bayes"],
                       models_dir=self.tmp.name)
        bundle = load_model("Naive Bayes", self.tmp.name)
        self.assertEqual(bundle["features"], ["a", "b", "c"])
        self.assertEqual(bundle["cutoff"], 90)
        self.assertEqual(bundle["n_train"], 400)
        self.assertEqual(bundle["train_presentations"], ["2013B", "2013J"])

    def test_risk_scores_are_probabilities_for_every_model(self):
        train_and_save(self.X, self.y, self.meta, cutoff=90, models_dir=self.tmp.name)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                risk = risk_scores(load_model(name, self.tmp.name), self.X)
                self.assertEqual(len(risk), len(self.X))
                self.assertTrue(np.all((risk >= 0) & (risk <= 1)))
                # At-risk rows should score higher on average.
                self.assertGreater(risk[self.y == 1].mean(), risk[self.y == 0].mean())

    def test_feature_order_comes_from_the_bundle(self):
        train_and_save(self.X, self.y, self.meta, cutoff=90, models=["Logistic Regression"],
                       models_dir=self.tmp.name)
        bundle = load_model("Logistic Regression", self.tmp.name)
        shuffled = self.X[["c", "a", "b"]]
        np.testing.assert_allclose(risk_scores(bundle, shuffled), risk_scores(bundle, self.X))

    def test_missing_model_file(self):
        with self.assertRaises(FileNotFoundError):
            load_model("XGBoost", self.tmp.name)


class SpreadTests(unittest.TestCase):
    def test_spread_covers_highest_to_lowest(self):
        table = pd.DataFrame({"risk": np.linspace(1, 0, 101)})
        picked = spread_rows(table, 5)
        self.assertEqual(list(picked["risk"].round(2)), [1.0, 0.75, 0.5, 0.25, 0.0])

    def test_spread_returns_everything_when_asking_for_more(self):
        table = pd.DataFrame({"risk": [0.9, 0.2]})
        self.assertEqual(len(spread_rows(table, 10)), 2)


if __name__ == "__main__":
    unittest.main()
