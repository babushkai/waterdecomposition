"""Split overlapping uses inside one event into additive layers, from steps in the flow.

When a second tap opens while the shower runs, the meter flow steps *up* by the tap's flow and later steps *down*
by about the same amount. Pairing those steps (as in Hart's edge-based NILM, and Flow Trace for water) peels the
tap off as its own layer. The first use in the event is the *base* layer and takes whatever flow remains.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def level_changes(x: np.ndarray, step: float) -> list[int]:
    """Bins where the flow moves to a new level: a jump of more than `step` that holds for at least 2 bins."""
    starts, level = [0], x[0]
    for i in range(1, len(x)):
        jumped = abs(x[i] - level) > step
        holds = i + 1 == len(x) or abs(x[i + 1] - x[i]) <= step
        if jumped and holds:
            starts.append(i)
            level = x[i]
        elif not jumped:
            level = 0.7 * level + 0.3 * x[i]          # follow slow drift within a level
    return starts


def split(x: np.ndarray, step: float = 150.0, tolerance: float = 0.35) -> np.ndarray:
    """Split one event's flow (mL per bin) into layers. Returns shape (n_layers, n_bins); the rows sum to x."""
    n = len(x)
    bounds = level_changes(x, step) + [n]
    levels = [np.median(x[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]

    open_layers = []          # overlay layers currently running: [flow, start bin]
    closed = []               # finished overlay layers: (start, end, flow)
    for a, before, after in zip(bounds[1:-1], levels[:-1], levels[1:]):
        change = after - before
        if change > step:                                   # something new started on top
            open_layers.append([change, a])
        elif change < -step and open_layers:                # something stopped: the layer with the closest flow
            k = min(range(len(open_layers)), key=lambda k: abs(open_layers[k][0] + change))
            if abs(open_layers[k][0] + change) <= tolerance * max(-change, open_layers[k][0]):
                flow, start = open_layers.pop(k)
                closed.append((start, a, flow))
    closed += [(start, n, flow) for flow, start in open_layers]

    overlays = np.zeros((len(closed), n))
    for row, (start, end, flow) in enumerate(closed):
        overlays[row, start:end] = flow
    stacked = overlays.sum(axis=0)
    too_much = stacked > x                                  # never take more than the meter saw
    overlays[:, too_much] *= x[too_much] / stacked[too_much]
    base = x - overlays.sum(axis=0)
    return np.vstack([base, overlays])


def split_events(flow: pd.Series, event_id: pd.Series, **kwargs) -> pd.DataFrame:
    """Split every event. Long format: one row per (bin, layer) with time, ml, event (layer id), parent, layer."""
    df = pd.DataFrame({"ml": flow, "event": event_id}).dropna()
    rows, next_id = [], 0
    for parent, g in df.groupby("event"):
        for k, layer_flow in enumerate(split(g.ml.to_numpy(), **kwargs)):
            on = layer_flow > 1
            if on.any():
                rows.append(pd.DataFrame({"time": g.index[on], "ml": layer_flow[on], "event": next_id,
                                          "parent": parent, "layer": k}))
                next_id += 1
    return pd.concat(rows, ignore_index=True)


def label_layers(layers: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Ground truth for a layer: the category whose true flow covers the layer's flow best."""
    true_flow = truth.loc[layers.time].to_numpy()
    covered = np.minimum(true_flow, layers.ml.to_numpy()[:, None])
    return pd.DataFrame(covered, columns=truth.columns).groupby(layers.event.to_numpy()).sum().idxmax(axis=1)


def allocate_layers(layers: pd.DataFrame, labels: pd.Series, index: pd.DatetimeIndex, categories: list[str]) -> pd.DataFrame:
    """Give each layer's flow to its predicted category, and add the layers back up per bin."""
    one_hot = pd.get_dummies(layers.event.map(labels)).reindex(columns=categories, fill_value=False).astype(float)
    return one_hot.mul(layers.ml.to_numpy(), axis=0).groupby(layers.time.to_numpy()).sum().reindex(index, fill_value=0.0)
