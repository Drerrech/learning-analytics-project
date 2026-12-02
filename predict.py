"""Flag at-risk students on the cut-off day with a saved final model.

Usage:
    python predict.py --course DDD --presentation 2014J --top 10
    python predict.py --course DDD --presentation 2014J --top 10 --spread
    python predict.py --student 28400 --model "Logistic Regression"
    python predict.py --models-dir models/train2013 --course DDD --presentation 2014J

The OULAD data is historical, so the real final result is shown next to each
prediction. On day 90 an advisor would not know it yet. For an honest demo,
use the 2013-only models (train_final.py --train-year 2013) on a 2014
presentation: those students were never seen in training.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from oulad.data import load_tables
from oulad.features import CUTOFF_DAY, build_features
from oulad.final import MODELS_DIR, load_model, risk_scores, spread_rows
from oulad.models import MODEL_NAMES

SHOWN = ["weighted_score", "n_submitted", "n_missed", "total_clicks", "days_since_last"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict at-risk students.")
    parser.add_argument("--model", default="Random Forest", choices=MODEL_NAMES)
    parser.add_argument("--student", type=int, help="student id")
    parser.add_argument("--course", help="course module, e.g. DDD")
    parser.add_argument("--presentation", help="presentation, e.g. 2014J")
    parser.add_argument("--top", type=int, default=10, help="how many students to list")
    parser.add_argument("--spread", action="store_true",
                        help="list students from the whole risk range (highest to lowest) "
                             "instead of only the highest")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    bundle = load_model(args.model, args.models_dir)
    cutoff = bundle.get("cutoff", CUTOFF_DAY)
    X, _, meta = build_features(load_tables(), cutoff)

    rows = pd.Series(True, index=meta.index)
    if args.student is not None:
        rows &= meta["id_student"] == args.student
    if args.course:
        rows &= meta["code_module"] == args.course
    if args.presentation:
        rows &= meta["code_presentation"] == args.presentation
    if not rows.any():
        print("No matching student registration is active on the cut-off day "
              "(the student may have withdrawn before it).")
        return 1

    table = meta[rows].copy()
    table["risk"] = risk_scores(bundle, X[rows])
    table["flag"] = table["risk"].map(lambda r: "AT RISK" if r >= 0.5 else "ok")
    table = pd.concat([table, X.loc[rows, SHOWN].round(1)], axis=1)
    table = table.sort_values("risk", ascending=False)
    flagged = (table["flag"] == "AT RISK").sum()

    print(f"{bundle['model_name']} trained on {bundle['n_train']} students, "
          f"cut-off day {cutoff}")
    print(f"{len(table)} registration(s) matched, {flagged} flagged at risk")
    seen = table["code_presentation"].isin(bundle["train_presentations"])
    if seen.any():
        print(f"Note: {seen.sum()} of these students were in the training data, so their "
              "scores are optimistic. Use --models-dir models/train2013 with a 2014 "
              "presentation to see predictions on unseen students.")
    print()
    columns = ["code_module", "code_presentation", "id_student", "risk", "flag",
               *SHOWN, "final_result"]
    if args.student is not None:
        shown = table[columns]
    elif args.spread:
        shown = spread_rows(table[columns], args.top)
    else:
        shown = table[columns].head(args.top)
    print(shown.to_string(index=False, formatters={"risk": "{:.0%}".format}))
    print("\nfinal_result = the real outcome, not known on the cut-off day")
    return 0


if __name__ == "__main__":
    sys.exit(main())
