"""Turn the OULAD tables into one feature vector per student registration.

A registration is one student taking one course presentation. Everything is
computed as it would have been known on the cut-off day (day 90 by default,
counted from the start of the presentation): only clicks before the cut-off,
only assessments due before the cut-off, and only submissions made before it.
"""

import numpy as np
import pandas as pd

from .data import KEY, PRESENTATION

CUTOFF_DAY = 90
RECENT_WINDOW = 30  # days counted by clicks_last30
NO_ACTIVITY_GAP = 30  # extra days added to days_since_last for students with no clicks

AT_RISK_RESULTS = {"Fail", "Withdrawn"}

ASSESSMENT_FEATURES = ["mean_score", "weighted_score", "n_submitted", "n_missed", "n_late"]
ENGAGEMENT_FEATURES = ["total_clicks", "active_days", "days_since_last", "clicks_last30"]
FORUM_FEATURES = ["forum_clicks"]
MODULES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
MODULE_FEATURES = [f"module_{m}" for m in MODULES]
CORE_FEATURES = ASSESSMENT_FEATURES + ENGAGEMENT_FEATURES + FORUM_FEATURES + MODULE_FEATURES

DEMOGRAPHIC_FEATURES = [
    "gender_male", "age_band", "highest_education", "imd_band", "imd_missing",
    "disability", "num_of_prev_attempts", "studied_credits",
]
ALL_FEATURES = CORE_FEATURES + DEMOGRAPHIC_FEATURES

AGE_ORDER = {"0-35": 0, "35-55": 1, "55<=": 2}
EDUCATION_ORDER = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}
# The raw data writes the second band as "10-20" without the percent sign.
IMD_ORDER = {f"{10 * i}-{10 * (i + 1)}%": i for i in range(10)} | {"10-20": 1}


def select_population(tables: dict, cutoff: int = CUTOFF_DAY) -> pd.DataFrame:
    """Registrations still active on the cut-off day, with the binary label.

    Students who unregistered on or before the cut-off are dropped: they have
    already withdrawn, so there is nothing left to predict. Students who
    registered after the cut-off are dropped too, since they had not started.
    """
    reg = tables["student_registration"]
    info = tables["student_info"]
    df = info.merge(reg, on=KEY, how="inner")
    withdrawn_early = df["date_unregistration"].notna() & (df["date_unregistration"] <= cutoff)
    registered_late = df["date_registration"].notna() & (df["date_registration"] > cutoff)
    df = df[~withdrawn_early & ~registered_late].copy()
    df["at_risk"] = df["final_result"].isin(AT_RISK_RESULTS).astype(int)
    return df.reset_index(drop=True)


def assessment_features(tables: dict, population: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Scores and submission behaviour for assessments due before the cut-off."""
    assessments = tables["assessments"]
    due = assessments[(assessments["assessment_type"] != "Exam") & (assessments["date"] < cutoff)]
    due = due[PRESENTATION + ["id_assessment", "date", "weight"]]

    # Every (student, due assessment) pair, then attach the submission if it
    # happened before the cut-off.
    pairs = population[KEY].merge(due, on=PRESENTATION, how="inner")
    subs = tables["student_assessment"]
    subs = subs[subs["date_submitted"] < cutoff]
    pairs = pairs.merge(
        subs[["id_student", "id_assessment", "date_submitted", "score"]],
        on=["id_student", "id_assessment"], how="left",
    )
    pairs["submitted"] = pairs["date_submitted"].notna()
    pairs["late"] = pairs["submitted"] & (pairs["date_submitted"] > pairs["date"])
    # Missed or unscored work counts as 0 in the weighted score.
    pairs["score0"] = pairs["score"].where(pairs["submitted"], 0).fillna(0)
    pairs["w_score"] = pairs["score0"] * pairs["weight"]

    g = pairs.groupby(KEY)
    out = pd.DataFrame({
        "n_due": g.size(),
        "n_submitted": g["submitted"].sum(),
        "n_late": g["late"].sum(),
        "mean_score": g["score"].mean(),  # mean over submitted, scored work only
        "weight_sum": g["weight"].sum(),
        "w_score_sum": g["w_score"].sum(),
        "plain_mean": g["score0"].mean(),
    })
    # Some courses give early assessments zero weight; fall back to the plain
    # mean over due assessments (missed = 0) there.
    out["weighted_score"] = np.where(
        out["weight_sum"] > 0, out["w_score_sum"] / out["weight_sum"].where(out["weight_sum"] > 0),
        out["plain_mean"],
    )
    out["n_missed"] = out["n_due"] - out["n_submitted"]
    return out[ASSESSMENT_FEATURES]


def engagement_features(tables: dict, population: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Click-based engagement and forum activity before the cut-off."""
    clicks = tables["student_vle"]
    clicks = clicks[clicks["date"] < cutoff]
    clicks = clicks.merge(tables["vle"], on="id_site", how="left")
    clicks = clicks.merge(population[KEY], on=KEY, how="inner")

    g = clicks.groupby(KEY)
    out = pd.DataFrame({
        "total_clicks": g["sum_click"].sum(),
        "active_days": g["date"].nunique(),
        "days_since_last": cutoff - g["date"].max(),
    })
    recent = clicks[clicks["date"] >= cutoff - RECENT_WINDOW]
    out["clicks_last30"] = recent.groupby(KEY)["sum_click"].sum()
    forum = clicks[clicks["activity_type"] == "forumng"]
    out["forum_clicks"] = forum.groupby(KEY)["sum_click"].sum()
    return out


def demographic_features(population: pd.DataFrame) -> pd.DataFrame:
    """Encode the seven selected demographic fields as numbers."""
    p = population
    imd = p["imd_band"].map(IMD_ORDER)
    out = pd.DataFrame({
        "gender_male": (p["gender"] == "M").astype(int),
        "age_band": p["age_band"].map(AGE_ORDER),
        "highest_education": p["highest_education"].map(EDUCATION_ORDER),
        "imd_band": imd.fillna(imd.median()),
        "imd_missing": imd.isna().astype(int),
        "disability": (p["disability"] == "Y").astype(int),
        "num_of_prev_attempts": p["num_of_prev_attempts"],
        "studied_credits": p["studied_credits"],
    }, index=p.index)
    return out


def build_features(tables: dict, cutoff: int = CUTOFF_DAY, demographics: bool = True):
    """Return (X, y, meta) for every registration active on the cut-off day.

    X    -- DataFrame of numeric features (columns ALL_FEATURES or CORE_FEATURES)
    y    -- Series, 1 = at risk (Fail or Withdrawn), 0 = Pass or Distinction
    meta -- DataFrame with the registration key and final_result, row-aligned
    """
    pop = select_population(tables, cutoff)
    keyed = pop.set_index(KEY)

    assess = assessment_features(tables, pop, cutoff).reindex(keyed.index)
    engage = engagement_features(tables, pop, cutoff).reindex(keyed.index)
    X = pd.concat([assess, engage], axis=1).reset_index(drop=True)

    # Students with nothing due or no clicks get zeros; a student with no
    # clicks at all is treated as inactive for longer than anyone who clicked.
    X["days_since_last"] = X["days_since_last"].fillna(cutoff + NO_ACTIVITY_GAP)
    X = X.fillna(0)

    for m in MODULES:
        X[f"module_{m}"] = (pop["code_module"] == m).astype(int)

    columns = CORE_FEATURES
    if demographics:
        X = pd.concat([X, demographic_features(pop)], axis=1)
        columns = ALL_FEATURES
    X = X[columns].astype(float)

    y = pop["at_risk"].rename("at_risk")
    meta = pop[KEY + ["final_result"]]
    return X, y, meta
