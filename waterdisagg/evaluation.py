"""Scoring and plotting helpers."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Validated categorical palette, fixed order: one colour per category, never re-cycled
COLORS = {"shower": "#257de0", "toilet": "#f47230", "kitchen": "#00b894",
          "washbasin": "#f2a600", "bidet": "#ee7fac", "laundry": "#008a17"}


def estimation_accuracy(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """NILM Estimation Accuracy (Kolter & Johnson 2011): 1 = perfect, 0 = every litre in the wrong place."""
    error = (pred - truth).abs()
    per_category = 1 - error.sum() / (2 * truth.sum())
    overall = 1 - error.values.sum() / (2 * truth.values.sum())
    return pd.concat([pd.Series({"overall": overall}), per_category])


def compare(results: dict[str, pd.DataFrame], truth: pd.DataFrame) -> pd.DataFrame:
    """One row per method: estimation accuracy overall and per category, plus the worst share error."""
    rows = {}
    for name, pred in results.items():
        share_error_pp = 100 * (pred.sum() - truth.sum()).abs().max() / truth.values.sum()
        rows[name] = estimation_accuracy(pred, truth).add_prefix("EA ").to_dict() | {"max share error (pp)": share_error_pp}
    return pd.DataFrame(rows).T


def set_style():
    sns.set_theme(style="whitegrid", rc={"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def plot_stacked_flow(ax, volumes: pd.DataFrame, title: str = ""):
    """Stacked area of flow per category (input in mL per 10 s bin, plotted in L/min)."""
    lpm = volumes * 6 / 1000
    ax.stackplot(lpm.index, lpm.T.to_numpy(), labels=lpm.columns, colors=[COLORS[c] for c in lpm.columns], step="post")
    ax.set(ylabel="L/min", title=title)
    ax.title.set_ha("left"); ax.title.set_x(0)


def plot_heatmap(matrix: pd.DataFrame, title: str, ax=None, fmt=".2f"):
    ax = ax or plt.gca()
    sns.heatmap(matrix, annot=True, fmt=fmt, cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax)
    ax.set_title(title, loc="left")
    return ax
