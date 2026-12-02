"""Unit tests for the feature builder, on a tiny hand-made dataset.

Run from the project folder:  python -m unittest discover tests
"""

import unittest

import pandas as pd

from oulad.features import ALL_FEATURES, CORE_FEATURES, build_features

CUTOFF = 90


def tiny_tables() -> dict:
    """One course presentation (AAA 2013J), four students.

    1 -- passes; submits both early assessments, one of them late; clicks before
         and after the cut-off (the later clicks must be ignored).
    2 -- fails; submits nothing; no clicks at all.
    3 -- withdraws on day 50, before the cut-off; must be dropped.
    4 -- withdraws on day 150, after the cut-off; kept and labelled at risk.
    """
    pres = {"code_module": "AAA", "code_presentation": "2013J"}
    students = [1, 2, 3, 4]
    info = pd.DataFrame([{
        **pres, "id_student": s, "gender": g, "region": "Wales",
        "highest_education": "A Level or Equivalent", "imd_band": imd,
        "age_band": "0-35", "num_of_prev_attempts": 0, "studied_credits": 60,
        "disability": "N", "final_result": r,
    } for s, g, imd, r in [
        (1, "M", "10-20", "Pass"), (2, "F", None, "Fail"),
        (3, "F", "0-10%", "Withdrawn"), (4, "M", "90-100%", "Withdrawn"),
    ]])
    reg = pd.DataFrame([{**pres, "id_student": s, "date_registration": -10,
                         "date_unregistration": u}
                        for s, u in [(1, None), (2, None), (3, 50), (4, 150)]])
    assessments = pd.DataFrame([
        {**pres, "id_assessment": 10, "assessment_type": "TMA", "date": 20, "weight": 25},
        {**pres, "id_assessment": 11, "assessment_type": "TMA", "date": 60, "weight": 75},
        {**pres, "id_assessment": 12, "assessment_type": "TMA", "date": 120, "weight": 0},
        {**pres, "id_assessment": 13, "assessment_type": "Exam", "date": None, "weight": 100},
    ])
    student_assessment = pd.DataFrame([
        {"id_assessment": 10, "id_student": 1, "date_submitted": 18, "is_banked": 0, "score": 80},
        {"id_assessment": 11, "id_student": 1, "date_submitted": 65, "is_banked": 0, "score": 60},
        {"id_assessment": 12, "id_student": 1, "date_submitted": 110, "is_banked": 0, "score": 99},
        {"id_assessment": 10, "id_student": 4, "date_submitted": 95, "is_banked": 0, "score": 70},
    ])
    vle = pd.DataFrame({"id_site": [100, 200], "activity_type": ["oucontent", "forumng"]})
    student_vle = pd.DataFrame([
        {**pres, "id_student": 1, "id_site": 100, "date": -5, "sum_click": 10},
        {**pres, "id_student": 1, "id_site": 200, "date": 70, "sum_click": 4},
        {**pres, "id_student": 1, "id_site": 100, "date": 89, "sum_click": 6},
        {**pres, "id_student": 1, "id_site": 100, "date": 90, "sum_click": 1000},  # on cut-off
        {**pres, "id_student": 4, "id_site": 200, "date": 30, "sum_click": 3},
    ])
    courses = pd.DataFrame([{**pres, "module_presentation_length": 268}])
    return {
        "courses": courses, "assessments": assessments,
        "student_assessment": student_assessment, "student_info": info,
        "student_registration": reg, "vle": vle, "student_vle": student_vle,
    }


class FeatureTests(unittest.TestCase):
    def setUp(self):
        X, y, meta = build_features(tiny_tables(), CUTOFF)
        self.X = X.set_index(meta["id_student"])
        self.y = y.set_axis(meta["id_student"])

    def test_early_withdrawal_dropped(self):
        self.assertEqual(sorted(self.X.index), [1, 2, 4])

    def test_labels(self):
        self.assertEqual(self.y.to_dict(), {1: 0, 2: 1, 4: 1})

    def test_columns_and_no_missing_values(self):
        self.assertEqual(list(self.X.columns), ALL_FEATURES)
        self.assertFalse(self.X.isna().any().any())

    def test_core_only(self):
        X, _, _ = build_features(tiny_tables(), CUTOFF, demographics=False)
        self.assertEqual(list(X.columns), CORE_FEATURES)

    def test_clicks_after_cutoff_ignored(self):
        s = self.X.loc[1]
        self.assertEqual(s.total_clicks, 20)  # 10 + 4 + 6, not the 1000 on day 90
        self.assertEqual(s.active_days, 3)
        self.assertEqual(s.days_since_last, 1)  # last click on day 89
        self.assertEqual(s.clicks_last30, 10)  # days 60-89
        self.assertEqual(s.forum_clicks, 4)

    def test_assessments(self):
        s = self.X.loc[1]
        # Only assessments 10 and 11 are due before day 90.
        self.assertEqual(s.n_submitted, 2)
        self.assertEqual(s.n_missed, 0)
        self.assertEqual(s.n_late, 1)
        self.assertEqual(s.mean_score, 70)
        self.assertEqual(s.weighted_score, (80 * 25 + 60 * 75) / 100)

    def test_submission_after_cutoff_counts_as_missed(self):
        s = self.X.loc[4]
        self.assertEqual(s.n_submitted, 0)
        self.assertEqual(s.n_missed, 2)
        self.assertEqual(s.mean_score, 0)

    def test_student_without_clicks(self):
        s = self.X.loc[2]
        self.assertEqual(s.total_clicks, 0)
        self.assertEqual(s.days_since_last, CUTOFF + 30)

    def test_demographics(self):
        self.assertEqual(self.X.loc[1, "imd_band"], 1)  # "10-20" without %
        self.assertEqual(self.X.loc[2, "imd_missing"], 1)
        self.assertEqual(self.X.loc[1, "gender_male"], 1)
        self.assertEqual(self.X.loc[1, "module_AAA"], 1)


if __name__ == "__main__":
    unittest.main()
