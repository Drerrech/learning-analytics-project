"""Compare finished runs: the cut-off tradeoff and the effect of demographics.

Usage:
    python compare_runs.py

Needs these folders in results/ (from run_experiments.py):
    main       day 90, core + demographics   (python run_experiments.py)
    core_only  day 90, core only             (--core-only --name core_only)
    day60      day 60                        (--cutoff 60 --name day60)
    day120     day 120                       (--cutoff 120 --name day120)

Writes results/comparison.md and results/comparison_cutoffs.png.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from oulad import plots
from oulad.data import load_tables
from oulad.evaluate import METRICS
from oulad.features import build_features
from oulad.models import MODEL_NAMES

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CUTOFF_RUNS = {60: "day60", 90: "main", 120: "day120"}


def load_folds(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name / "folds.csv")


def means(folds: pd.DataFrame) -> pd.DataFrame:
    return folds.groupby("model")[METRICS].mean().loc[MODEL_NAMES]


def paired_difference(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> pd.DataFrame:
    """a minus b, fold by fold. Both runs must use the same folds (same rows,
    labels and seeds), which holds for main vs core_only."""
    key = ["trial", "fold", "model"]
    merged = a[key + [metric]].merge(b[key + [metric]], on=key, suffixes=("_a", "_b"))
    merged["diff"] = merged[f"{metric}_a"] - merged[f"{metric}_b"]
    g = merged.groupby("model")["diff"]
    return pd.DataFrame({
        "mean diff": g.mean(), "std diff": g.std(),
        "folds where a > b": g.apply(lambda d: f"{(d > 0).mean():.0%}"),
    }).loc[MODEL_NAMES]


def md_table(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| | " + " | ".join(map(str, cols)) + " |", "|---|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    tables = load_tables()
    out = ["# Comparison runs", ""]

    # Cut-off tradeoff.
    population = {}
    for day in CUTOFF_RUNS:
        _, y, _ = build_features(tables, day)
        population[day] = (len(y), y.mean())
    cut = {day: means(load_folds(name)) for day, name in CUTOFF_RUNS.items()}
    out += ["## Cut-off day (core + demographics)", "",
            "| Cut-off | Students still enrolled | At risk |", "|---|---|---|"]
    out += [f"| Day {d} | {n:,} | {r:.1%} |" for d, (n, r) in population.items()]
    for metric in ["roc_auc", "f1"]:
        df = pd.DataFrame({f"day {d}": cut[d][metric] for d in CUTOFF_RUNS})
        df["60 → 90"] = df["day 90"] - df["day 60"]
        df["90 → 120"] = df["day 120"] - df["day 90"]
        out += ["", f"### {metric.upper().replace('_', '-')} (mean over 250 folds)", "",
                md_table(df)]

    # Demographics.
    full, core = load_folds("main"), load_folds("core_only")
    out += ["", "## Core only vs core + demographics (day 90)", ""]
    df = pd.DataFrame({"core + demographics": means(full)["roc_auc"],
                       "core only": means(core)["roc_auc"]})
    out += ["ROC-AUC:", "", md_table(df), ""]
    for metric in ["roc_auc", "f1"]:
        out += [f"Paired {metric.upper().replace('_', '-')} difference, "
                "(core + demographics) − (core only), same 250 folds:", "",
                md_table(paired_difference(full, core, metric), "{:+.4f}"), ""]

    (RESULTS_DIR / "comparison.md").write_text("\n".join(out) + "\n")
    plots.cutoff_tradeoff(cut, RESULTS_DIR / "comparison_cutoffs.png")
    print("\n".join(out))
    print(f"\nSaved {RESULTS_DIR / 'comparison.md'} and comparison_cutoffs.png")


if __name__ == "__main__":
    main()
