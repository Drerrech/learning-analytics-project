"""Build the feature table and print a summary.

Usage:
    python build_features.py [--cutoff 90] [--core-only]

Writes data/features_day<cutoff>.csv (features, label and registration key).
"""

import argparse
import time

import pandas as pd

from oulad.data import DATA_DIR, load_tables
from oulad.features import CUTOFF_DAY, build_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OULAD feature vectors.")
    parser.add_argument("--cutoff", type=int, default=CUTOFF_DAY, help="cut-off day")
    parser.add_argument("--core-only", action="store_true", help="leave out demographics")
    args = parser.parse_args()

    start = time.time()
    tables = load_tables()
    X, y, meta = build_features(tables, args.cutoff, demographics=not args.core_only)
    print(f"Built {X.shape[0]} rows x {X.shape[1]} features in {time.time() - start:.0f}s")
    print(f"At-risk share: {y.mean():.3f}\n")

    summary = X.describe().T[["mean", "std", "min", "50%", "max"]]
    summary["at_risk_corr"] = X.corrwith(y)
    print(summary.round(3).to_string())

    suffix = "_core" if args.core_only else ""
    out = DATA_DIR / f"features_day{args.cutoff}{suffix}.csv"
    pd.concat([meta, X, y], axis=1).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
