"""Repeated stratified k-fold evaluation, and a train-2013 / test-2014 split."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import MODEL_NAMES, make_pipeline

METRICS = ["precision", "recall", "f1", "roc_auc"]


def score_model(pipeline, X_test, y_test) -> dict:
    """The four metrics for the at-risk class (label 1)."""
    pred = pipeline.predict(X_test)
    model = pipeline[-1]
    if hasattr(model, "predict_proba"):
        score = pipeline.predict_proba(X_test)[:, 1]
    else:  # LinearSVC has no probabilities; its margin ranks students just as well
        score = pipeline.decision_function(X_test)
    return {
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, score),
    }


def repeated_cv(X: pd.DataFrame, y: pd.Series, n_trials: int = 25, n_folds: int = 10,
                models=MODEL_NAMES, seed: int = 0, smote: bool = True,
                out_csv: Path | None = None, log=print) -> pd.DataFrame:
    """Run n_trials independent shuffles of stratified n_folds-fold CV.

    Every model sees exactly the same folds within a trial. Returns one row per
    (trial, fold, model). If out_csv is given, rows are written as they come in
    so a long run can be watched and nothing is lost if it stops.
    """
    X, y = X.to_numpy(), y.to_numpy()
    rows = []
    start = time.time()
    for trial in range(n_trials):
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + trial)
        for fold, (train, test) in enumerate(splitter.split(X, y)):
            for name in models:
                t0 = time.time()
                pipe = make_pipeline(name, seed=seed + trial, smote=smote)
                pipe.fit(X[train], y[train])
                row = {"trial": trial, "fold": fold, "model": name,
                       **score_model(pipe, X[test], y[test]),
                       "seconds": time.time() - t0}
                rows.append(row)
                if out_csv is not None:
                    pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False,
                                               header=not Path(out_csv).exists())
        done = (trial + 1) / n_trials
        elapsed = time.time() - start
        log(f"trial {trial + 1}/{n_trials} done, {elapsed / 60:.1f} min elapsed, "
            f"~{elapsed / done * (1 - done) / 60:.1f} min left")
    return pd.DataFrame(rows)


def out_of_fold_scores(X: pd.DataFrame, y: pd.Series, n_folds: int = 10,
                       models=MODEL_NAMES, seed: int = 0) -> pd.DataFrame:
    """One shuffled k-fold pass; every student is scored by a model that never
    trained on them. Returns a risk score and a 0/1 prediction per model, used
    for ROC curves and confusion matrices."""
    X_np, y_np = X.to_numpy(), y.to_numpy()
    out = pd.DataFrame({"y": y_np})
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for name in models:
        score = np.zeros(len(y_np))
        pred = np.zeros(len(y_np), dtype=int)
        for train, test in splitter.split(X_np, y_np):
            pipe = make_pipeline(name, seed=seed).fit(X_np[train], y_np[train])
            pred[test] = pipe.predict(X_np[test])
            if hasattr(pipe[-1], "predict_proba"):
                score[test] = pipe.predict_proba(X_np[test])[:, 1]
            else:
                score[test] = pipe.decision_function(X_np[test])
        out[f"{name}|score"] = score
        out[f"{name}|pred"] = pred
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric per model, over all folds."""
    agg = results.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    order = [m for m in MODEL_NAMES if m in agg.index]
    return agg.loc[order]


def format_summary(summary: pd.DataFrame) -> str:
    """Markdown table with mean ± std per metric."""
    lines = ["| Model | " + " | ".join(METRICS) + " |",
             "|---|" + "---|" * len(METRICS)]
    for model, row in summary.iterrows():
        cells = [f"{row[(m, 'mean')]:.3f} ± {row[(m, 'std')]:.3f}" for m in METRICS]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def train2013_predictions(X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame,
                          models=MODEL_NAMES, seed: int = 0) -> pd.DataFrame:
    """Train on the 2013 presentations and predict every 2014 student.

    This mimics real use: a model built from last year's students is used to
    flag this year's. The models are the same as `train_final.py --train-year
    2013` saves (same rows, same seed). Returns y plus a risk score and a 0/1
    prediction per model, in the same layout as out_of_fold_scores.
    """
    train = meta["code_presentation"].str.startswith("2013").to_numpy()
    test = ~train
    # Select rows first, then convert, exactly as train_final.py does. The values
    # are the same either way, but the array layout differs, and SMOTE's
    # nearest-neighbour search can then break distance ties differently.
    X_train, y_train = X[train].to_numpy(), y[train].to_numpy()
    X_test = X[test].to_numpy()
    out = pd.DataFrame({"y": y[test].to_numpy()})
    for name in models:
        pipe = make_pipeline(name, seed=seed).fit(X_train, y_train)
        out[f"{name}|pred"] = pipe.predict(X_test)
        if hasattr(pipe[-1], "predict_proba"):
            out[f"{name}|score"] = pipe.predict_proba(X_test)[:, 1]
        else:
            out[f"{name}|score"] = pipe.decision_function(X_test)
    out.attrs["n_train"], out.attrs["n_test"] = int(train.sum()), int(test.sum())
    return out


def scores_from_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """The four metrics per model from a predictions table (y, model|pred, model|score)."""
    models = [m for m in MODEL_NAMES if f"{m}|pred" in preds]
    rows = []
    for name in models:
        pred, score = preds[f"{name}|pred"], preds[f"{name}|score"]
        rows.append({"model": name,
                     "precision": precision_score(preds["y"], pred, zero_division=0),
                     "recall": recall_score(preds["y"], pred),
                     "f1": f1_score(preds["y"], pred),
                     "roc_auc": roc_auc_score(preds["y"], score)})
    return pd.DataFrame(rows).set_index("model")


def train2013_scores(X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame,
                     models=MODEL_NAMES, seed: int = 0) -> pd.DataFrame:
    """Precision, recall, F1 and ROC-AUC of the 2013-trained models on 2014."""
    preds = train2013_predictions(X, y, meta, models, seed)
    out = scores_from_predictions(preds)
    out.attrs.update(preds.attrs)
    return out


def feature_importance(X: pd.DataFrame, y: pd.Series, seed: int = 0) -> pd.DataFrame:
    """Impurity-based importances of Random Forest and XGBoost fit on all data."""
    out = {}
    for name in ["Random Forest", "XGBoost"]:
        pipe = make_pipeline(name, seed=seed)
        pipe.fit(X.to_numpy(), y.to_numpy())
        out[name] = pipe[-1].feature_importances_
    df = pd.DataFrame(out, index=X.columns)
    return df.sort_values("XGBoost", ascending=False)


def class_balance(y: pd.Series) -> str:
    counts = np.bincount(y.to_numpy())
    return f"{counts[1]} at risk / {counts[0]} not at risk ({counts[1] / counts.sum():.1%} at risk)"
