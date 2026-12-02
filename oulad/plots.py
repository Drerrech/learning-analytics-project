"""Figures for the report: metric comparison, ROC curves, fold spread,
confusion matrices and feature importance."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

from .evaluate import METRICS  # noqa: E402
from .models import MODEL_NAMES  # noqa: E402

# Colours: one categorical slot per model, in fixed order.
MODEL_COLORS = dict(zip(MODEL_NAMES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
BAR_COLOR = "#2a78d6"
INK, INK_2 = "#0b0b0b", "#52514e"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
BLUES = ["#f4f8fd", "#86b6ef", "#2a78d6", "#184f95"]  # light -> dark, one hue

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.axisbelow": True,
})


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def metric_bars(summary: pd.DataFrame, path,
                title: str = "Mean ± 1 std over 25 trials × 10 folds (250 test folds per model)"
                ) -> None:
    """Small multiples: one panel per metric, mean with ±1 std error bars.

    `summary` has (metric, "mean") and (metric, "std") columns, as written by
    run_experiments.py. A plain table with one column per metric (a single
    train/test split) is drawn without error bars.
    """
    if not isinstance(summary.columns, pd.MultiIndex):
        summary = pd.concat({"mean": summary[METRICS]}, axis=1).swaplevel(axis=1)
    models = list(summary.index)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, metric in zip(axes, METRICS):
        mean = summary[(metric, "mean")].to_numpy()
        has_std = (metric, "std") in summary.columns
        std = summary[(metric, "std")].to_numpy() if has_std else np.zeros_like(mean)
        ax.barh(y, mean, height=0.6, color=BAR_COLOR, xerr=std if has_std else None,
                error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        lo = max(0.0, np.floor((mean - std).min() * 10) / 10 - 0.1)
        for yi, m in zip(y, mean):
            ax.text(lo + 0.01, yi, f"{m:.3f}", va="center", ha="left", color="white",
                    fontsize=9, fontweight="bold")
        ax.set_xlim(lo, 1.0)
        ax.set_title(METRIC_LABELS[metric])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, models)
    fig.suptitle(title, x=0.01, ha="left", color=INK_2, fontsize=10, y=1.02)
    _save(fig, path)


def fold_spread(folds: pd.DataFrame, path, metric: str = "roc_auc") -> None:
    """Box plot of a metric across all test folds, one box per model."""
    models = [m for m in MODEL_NAMES if m in set(folds["model"])]
    data = [folds.loc[folds["model"] == m, metric] for m in models]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.boxplot(data, orientation="horizontal", tick_labels=models, widths=0.5, patch_artist=True,
               boxprops={"facecolor": "#86b6ef", "edgecolor": BAR_COLOR},
               medianprops={"color": INK, "linewidth": 1.5},
               whiskerprops={"color": INK_2}, capprops={"color": INK_2},
               flierprops={"marker": "o", "markersize": 4, "markerfacecolor": INK_2,
                           "markeredgecolor": "none", "alpha": 0.6})
    ax.invert_yaxis()
    ax.set_xlabel(f"{METRIC_LABELS[metric]} per test fold")
    ax.set_title(f"{METRIC_LABELS[metric]} across {len(data[0])} test folds", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def roc_curves(oof: pd.DataFrame, path) -> None:
    """Out-of-fold ROC curve per model, labelled directly and in the legend."""
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
    ax.text(0.62, 0.55, "chance (0.5)", color=INK_2, rotation=40, fontsize=9)
    models = [m for m in MODEL_NAMES if f"{m}|score" in oof]
    for name in models:
        fpr, tpr, _ = roc_curve(oof["y"], oof[f"{name}|score"])
        auc = roc_auc_score(oof["y"], oof[f"{name}|score"])
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2, label=f"{name} ({auc:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (passing students flagged)")
    ax.set_ylabel("True positive rate (at-risk students caught)")
    ax.set_title("ROC curves, out-of-fold predictions (one 10-fold pass)", loc="left")
    ax.legend(loc="lower right", frameon=False, title="Model (ROC-AUC)")
    _save(fig, path)


def confusion_matrices(oof: pd.DataFrame, path,
                       title: str = "Confusion matrices (out-of-fold, one 10-fold pass)"
                       ) -> None:
    """One 2x2 confusion matrix per model, counts and row percentages."""
    models = [m for m in MODEL_NAMES if f"{m}|pred" in oof]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.2))
    labels = ["Not at risk", "At risk"]
    for ax, name in zip(np.atleast_1d(axes), models):
        cm = confusion_matrix(oof["y"], oof[f"{name}|pred"])
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap=matplotlib.colors.ListedColormap(BLUES), vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                dark = rate[i, j] > 0.5
                ax.text(j, i, f"{cm[i, j]:,}\n{rate[i, j]:.0%}", ha="center", va="center",
                        color="white" if dark else INK, fontsize=10)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels if ax is np.atleast_1d(axes)[0] else ["", ""])
        ax.set_xlabel("Predicted")
        ax.set_title(name, fontsize=10)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Actual")
    fig.suptitle(f"{title}; % of each actual class",
                 x=0.01, ha="left", color=INK_2, fontsize=10, y=1.04)
    _save(fig, path)


def cutoff_tradeoff(by_cutoff: dict, path) -> None:
    """ROC-AUC and F1 against the cut-off day, one line per model.

    by_cutoff maps cut-off day -> DataFrame of mean metrics indexed by model.
    """
    days = sorted(by_cutoff)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric in zip(axes, ["roc_auc", "f1"]):
        for name in MODEL_NAMES:
            values = [by_cutoff[d].loc[name, metric] for d in days]
            ax.plot(days, values, color=MODEL_COLORS[name], linewidth=2, marker="o",
                    markersize=6, label=name)
        ax.set_xticks(days, [f"Day {d}" for d in days])
        ax.set_xlim(days[0] - 8, days[-1] + 8)
        ax.set_title(f"{METRIC_LABELS[metric]} by cut-off day", loc="left")
        ax.grid(axis="x", visible=False)
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Mean over 25 × 10-fold CV; later cut-off = more data but later warning",
                 x=0.01, ha="left", color=INK_2, fontsize=10, y=1.02)
    fig.tight_layout()
    _save(fig, path)


def feature_importance(importance: pd.DataFrame, path, top: int = 15) -> None:
    """Top features for Random Forest and XGBoost side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, model in zip(axes, ["Random Forest", "XGBoost"]):
        s = importance[model].sort_values(ascending=True).tail(top)
        ax.barh(s.index, s.to_numpy(), height=0.6, color=BAR_COLOR)
        for i, v in enumerate(s.to_numpy()):
            ax.text(v + s.max() * 0.01, i, f"{v:.3f}", va="center", color=INK_2, fontsize=8)
        ax.set_xlim(0, s.max() * 1.15)
        ax.set_title(f"{model}: top {top} features", loc="left")
        ax.set_xlabel("Importance (share of total)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)
