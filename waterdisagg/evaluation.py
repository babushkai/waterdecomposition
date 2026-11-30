"""Scoring and plotting helpers."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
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


def paired_bootstrap(results: dict[str, pd.DataFrame], truth: pd.DataFrame, baseline: str,
                     n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Is a method really better than `baseline`, or just lucky on this test period?

    Resamples whole days with replacement (usage within a day is correlated, so days are the independent unit)
    and recomputes every method's EA on the same resampled days. Reports EA minus the baseline's EA with a 95%
    interval, and how often the method came out ahead.
    """
    day = truth.index.normalize()
    total = truth.sum(axis=1).groupby(day).sum()
    errors = pd.DataFrame({name: (pred - truth).abs().sum(axis=1).groupby(day).sum() for name, pred in results.items()})
    keep = total > 0
    total, errors = total[keep].to_numpy(), errors[keep]

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(total), size=(n_resamples, len(total)))
    counts = np.apply_along_axis(np.bincount, 1, picks, minlength=len(total))       # times each day is drawn
    ea = 1 - (counts @ errors.to_numpy()) / (2 * (counts @ total))[:, None]
    diff = pd.DataFrame(ea - ea[:, [errors.columns.get_loc(baseline)]], columns=errors.columns)
    return pd.DataFrame({
        f"EA − {baseline}": diff.mean(),
        "95% low": diff.quantile(0.025),
        "95% high": diff.quantile(0.975),
        "share of resamples ahead": (diff > 0).mean(),
    }).drop(baseline)


def ea_where(pred: pd.DataFrame, truth: pd.DataFrame, mask) -> float:
    """Overall EA restricted to the bins in `mask`, e.g. only the bins of events where several fixtures overlap."""
    return estimation_accuracy(pred[mask], truth[mask])["overall"]
