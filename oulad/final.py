"""Final models: each pipeline refit once on all students, saved with joblib.

Cross-validation measures how well each model generalises; it doesn't pick any
settings. The final models therefore use the same fixed settings, trained on
every registration that is active on the cut-off day.
"""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .models import MODEL_NAMES, make_pipeline

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def model_path(name: str, models_dir: Path = MODELS_DIR) -> Path:
    slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    return Path(models_dir) / f"{slug}.joblib"


def train_and_save(X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame, cutoff: int,
                   models=MODEL_NAMES, models_dir: Path = MODELS_DIR,
                   seed: int = 0) -> list[Path]:
    """Fit each pipeline on the given rows and save it with the feature names it
    expects and the presentations it was trained on."""
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    presentations = sorted(set(meta["code_presentation"]))
    paths = []
    for name in models:
        pipe = make_pipeline(name, seed=seed)
        pipe.fit(X.to_numpy(), y.to_numpy())
        bundle = {
            "model_name": name, "pipeline": pipe, "features": list(X.columns),
            "cutoff": cutoff, "n_train": len(X), "train_presentations": presentations,
            "trained_on": date.today().isoformat(),
        }
        path = model_path(name, models_dir)
        joblib.dump(bundle, path)
        paths.append(path)
    return paths


def load_model(name: str, models_dir: Path = MODELS_DIR) -> dict:
    path = model_path(name, models_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python train_final.py` first.")
    return joblib.load(path)


def spread_rows(table: pd.DataFrame, n: int) -> pd.DataFrame:
    """n rows at evenly spaced positions of a table sorted by risk: the highest,
    the lowest and a mix in between, instead of only the top of the list."""
    if n >= len(table):
        return table
    positions = np.unique(np.linspace(0, len(table) - 1, n).round().astype(int))
    return table.iloc[positions]


def risk_scores(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """At-risk probability (0-1) for each row.

    The linear SVM has no probabilities, so its decision score is squashed
    through a logistic function. It ranks students the same way, but the value
    is not a calibrated probability.
    """
    pipe = bundle["pipeline"]
    X = X[bundle["features"]].to_numpy()
    if hasattr(pipe[-1], "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-pipe.decision_function(X)))
