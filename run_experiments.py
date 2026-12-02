"""Train and evaluate the five classifiers on the day-90 features.

Usage:
    python run_experiments.py              # full run: 25 trials x 10-fold CV
    python run_experiments.py --quick      # demo run: 1 trial x 5-fold CV (~1 minute)

Options:
    --trials N --folds K   change the CV protocol
    --cutoff DAY           simulated midterm cut-off (default 90)
    --core-only            leave out the demographic features
    --name NAME            results folder name (default: main, or quick)

Results are written to results/<name>/:
    folds.csv        every (trial, fold, model) score
    summary.md/.csv  mean ± std of precision, recall, F1 and ROC-AUC per model
    train2013_summary.csv  train on 2013 presentations, test on 2014
    importance.csv   Random Forest and XGBoost feature importances
"""

import argparse
import time
from pathlib import Path

from oulad.data import load_tables
from oulad.evaluate import (class_balance, feature_importance, format_summary,
                            repeated_cv, summarize, train2013_scores)
from oulad.features import CUTOFF_DAY, build_features

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate at-risk classifiers on OULAD.")
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="1 trial x 5 folds")
    parser.add_argument("--cutoff", type=int, default=CUTOFF_DAY)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--name", help="results folder name")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.quick:
        args.trials, args.folds = 1, 5
    name = args.name or ("quick" if args.quick else "main")
    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    X, y, meta = build_features(load_tables(), args.cutoff, demographics=not args.core_only)
    print(f"Cut-off day {args.cutoff}: {len(X)} students, {X.shape[1]} features, "
          f"{class_balance(y)}")
    print(f"Protocol: {args.trials} trial(s) x {args.folds}-fold stratified CV, "
          f"SMOTE on training folds only\n")

    folds_csv = out_dir / "folds.csv"
    folds_csv.unlink(missing_ok=True)
    results = repeated_cv(X, y, args.trials, args.folds, seed=args.seed, out_csv=folds_csv)

    summary = summarize(results)
    summary.to_csv(out_dir / "summary.csv")
    table = format_summary(summary)
    header = (f"Cut-off day {args.cutoff}, {len(X)} students, {X.shape[1]} features; "
              f"{args.trials} x {args.folds}-fold CV; mean ± std over "
              f"{args.trials * args.folds} folds.\n\n")
    (out_dir / "summary.md").write_text(header + table + "\n")
    print("\n" + table)

    by_year = train2013_scores(X, y, meta, seed=args.seed)
    by_year.to_csv(out_dir / "train2013_summary.csv")
    print(f"\nTrain on 2013 ({by_year.attrs['n_train']} students), "
          f"test on 2014 ({by_year.attrs['n_test']}):")
    print(by_year.round(3).to_string())

    importance = feature_importance(X, y, seed=args.seed)
    importance.to_csv(out_dir / "importance.csv")
    print("\nTop 10 features (XGBoost importance):")
    print(importance.head(10).round(3).to_string())

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Results in {out_dir}")


if __name__ == "__main__":
    main()
