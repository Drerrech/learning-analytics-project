"""Train the five final models on the day-90 students and save them.

Usage:
    python train_final.py                    # all students -> models/
    python train_final.py --train-year 2013  # 2013 only -> models/train2013/

The 2013-only models are for demonstrating predictions on students the model
has never seen (the 2014 presentations), as it would be used on a new cohort.
"""

import argparse
import time

from oulad.data import load_tables
from oulad.features import CUTOFF_DAY, build_features
from oulad.final import MODELS_DIR, train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save the final models.")
    parser.add_argument("--cutoff", type=int, default=CUTOFF_DAY)
    parser.add_argument("--train-year", choices=["2013", "2014"],
                        help="train only on presentations from this year")
    args = parser.parse_args()

    start = time.time()
    X, y, meta = build_features(load_tables(), args.cutoff)
    models_dir = MODELS_DIR
    if args.train_year:
        rows = meta["code_presentation"].str.startswith(args.train_year)
        X, y, meta = X[rows], y[rows], meta[rows]
        models_dir = MODELS_DIR / f"train{args.train_year}"
    print(f"Training on {len(X)} students, {X.shape[1]} features (cut-off day {args.cutoff})")
    for path in train_and_save(X, y, meta, args.cutoff, models_dir=models_dir):
        print(f"  saved {path.relative_to(MODELS_DIR.parent)} "
              f"({path.stat().st_size / 1e6:.1f} MB)")
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
