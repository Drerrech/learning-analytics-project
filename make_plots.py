"""Draw the report figures from a finished run.

Usage:
    python make_plots.py [--name main]

Reads results/<name>/ (from run_experiments.py) and writes PNGs to
results/<name>/figures/. ROC curves and confusion matrices need predictions,
so this also runs one extra 10-fold pass and refits the models on 2013 to
predict 2014 (about 30 seconds in all).
"""

import argparse
from pathlib import Path

import pandas as pd

from oulad import plots
from oulad.data import load_tables
from oulad.evaluate import out_of_fold_scores, scores_from_predictions, train2013_predictions
from oulad.features import CUTOFF_DAY, build_features

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the report figures.")
    parser.add_argument("--name", default="main", help="results folder name")
    parser.add_argument("--cutoff", type=int, default=CUTOFF_DAY)
    args = parser.parse_args()

    run_dir = RESULTS_DIR / args.name
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    summary = pd.read_csv(run_dir / "summary.csv", header=[0, 1], index_col=0)
    folds = pd.read_csv(run_dir / "folds.csv")
    importance = pd.read_csv(run_dir / "importance.csv", index_col=0)

    plots.metric_bars(summary, fig_dir / "metrics.png")
    plots.fold_spread(folds, fig_dir / "roc_auc_spread.png")
    plots.feature_importance(importance, fig_dir / "feature_importance.png")

    X, y, meta = build_features(load_tables(), args.cutoff)
    oof = out_of_fold_scores(X, y)
    plots.roc_curves(oof, fig_dir / "roc_curves.png")
    plots.confusion_matrices(oof, fig_dir / "confusion_matrices.png")

    by_year = train2013_predictions(X, y, meta)
    split = (f"Trained on 2013 ({by_year.attrs['n_train']:,} students), "
             f"tested on 2014 ({by_year.attrs['n_test']:,} students)")
    plots.confusion_matrices(by_year, fig_dir / "train2013_confusion_matrices.png", title=split)
    plots.metric_bars(scores_from_predictions(by_year), fig_dir / "train2013_metrics.png",
                      title=f"{split}; one split, so no error bars")

    for f in sorted(fig_dir.glob("*.png")):
        print(f"saved {f.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
