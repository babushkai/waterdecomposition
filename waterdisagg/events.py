"""Cut the aggregate flow into usage events and describe each event with features."""
from __future__ import annotations

import numpy as np
import pandas as pd

ML_PER_BIN_TO_L_PER_MIN = 6 / 1000   # for 10 s bins


def segment(flow: pd.Series, threshold: float = 20.0, max_gap: int = 2) -> pd.Series:
    """Give every bin the id of the usage event it belongs to (NaN when the house is idle).

    A bin is "on" when its volume exceeds `threshold` mL. Up to `max_gap` quiet bins between
    "on" bins are bridged, so one shower with a short pause stays one event.
    """
    on = flow > threshold
    on_recently = on.rolling(max_gap + 1, min_periods=1).max().astype(bool)
    on_soon = on[::-1].rolling(max_gap + 1, min_periods=1).max()[::-1].astype(bool)
    inside = on | (on_recently & on_soon)
    starts = inside & ~inside.shift(fill_value=False)
    return starts.cumsum().where(inside).rename("event")


def describe_events(flow: pd.Series, event_id: pd.Series, bin_seconds: int = 10) -> pd.DataFrame:
    """One row per event: timing, volume and flow-shape features."""
    df = pd.DataFrame({"ml": flow, "event": event_id}).dropna(subset=["event"])
    return _describe(df.assign(time=df.index), bin_seconds)


def describe_layers(layers: pd.DataFrame, bin_seconds: int = 10) -> pd.DataFrame:
    """Same features for the layers from `layers.split_events` (several layers can share a bin)."""
    events = _describe(layers, bin_seconds)
    info = layers.groupby("event")[["parent", "layer"]].first()
    events["layer"] = info.layer
    events["n_layers"] = info.parent.map(layers.groupby("parent").event.nunique())
    return events


def _describe(df: pd.DataFrame, bin_seconds: int) -> pd.DataFrame:
    """`df` has one row per (bin, event) with columns time, ml and event."""
    df = df.copy()
    df["lpm"] = df.ml * ML_PER_BIN_TO_L_PER_MIN
    df["change"] = df.groupby("event").lpm.diff().abs()
    df["step"] = df.change > 0.5
    df["flat"] = df.change < 0.2

    events = df.groupby("event").agg(
        start=("time", "first"),
        end=("time", "last"),
        n_bins=("ml", "size"),
        volume_l=("ml", "sum"),
        flow_mean=("lpm", "mean"),
        flow_max=("lpm", "max"),
        flow_std=("lpm", "std"),
        flow_median=("lpm", "median"),
        flow_p10=("lpm", lambda s: s.quantile(0.1)),
        flow_p90=("lpm", lambda s: s.quantile(0.9)),
        n_steps=("step", "sum"),
        flat_share=("flat", "mean"),
        max_change=("change", "max"),
    )
    events["volume_l"] /= 1000
    events["duration_s"] = events.n_bins * bin_seconds
    events["flow_cv"] = events.flow_std / events.flow_mean
    hour = events.start.dt.hour + events.start.dt.minute / 60
    events["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    events["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    events["weekday"] = events.start.dt.day_of_week
    return events


def one_hertz_features(flow_1s: pd.Series, event_id: pd.Series, bin_seconds: int = 10) -> pd.DataFrame:
    """Shape of each event at 1 s resolution: how fast the tap opens and closes, how steady the flow is.

    `flow_1s` is the 1 Hz aggregate (mL/s, idle seconds omitted); `event_id` comes from `segment` on the 10 s bins.
    Everything is relative to the event's median flow, so these features say nothing about volume.
    """
    df = pd.DataFrame({"x": flow_1s.to_numpy(), "event": event_id.reindex(flow_1s.index.floor(f"{bin_seconds}s")).to_numpy()},
                      index=flow_1s.index).dropna()
    by_event = df.groupby("event")
    df["rel"] = df.x / by_event.x.transform("median")
    df["jump"] = by_event.x.diff().abs() / by_event.x.transform("median")
    df["k"] = by_event.cumcount()                               # seconds since the event started
    df["k_left"] = by_event.x.transform("size") - 1 - df.k      # seconds until it ends
    near_full = df[df.rel >= 0.8].groupby("event")
    return pd.DataFrame({
        "hz_cv": by_event.x.std() / by_event.x.median(),
        "hz_roughness": by_event.jump.median(),
        "hz_jump_share": (df.jump > 0.3).groupby(df.event).mean(),
        "hz_peak": by_event.rel.max(),
        "hz_p10": by_event.rel.quantile(0.1),
        "hz_rise_s": near_full.k.min(),
        "hz_fall_s": near_full.k_left.min(),
        "hz_first_5s": df[df.k < 5].groupby("event").rel.mean(),
        "hz_last_5s": df[df.k_left < 5].groupby("event").rel.mean(),
    })


def add_context(events: pd.DataFrame, toilet_times: pd.Series | None = None) -> pd.DataFrame:
    """Add features about neighbouring events, e.g. a bidet use often follows a toilet flush.

    `toilet_times`: start times of known toilet flushes. If omitted, long flat low-flow events are used.
    Missing values (no previous event, no toilet yet) stay NaN; the gradient-boosting model handles them.
    """
    ev = events.sort_values("start").copy()
    ev["gap_before_s"] = (ev.start - ev.end.shift()).dt.total_seconds()
    ev["gap_after_s"] = (ev.start.shift(-1) - ev.end).dt.total_seconds()
    for col in ["duration_s", "volume_l", "flow_mean", "flow_max"]:
        ev[f"prev_{col}"] = ev[col].shift()
        ev[f"next_{col}"] = ev[col].shift(-1)

    if toilet_times is None:
        toilet_times = ev.start[(ev.duration_s >= 300) & (ev.flow_std < 0.15)]
    toilets = pd.DataFrame({"toilet": pd.Series(toilet_times).sort_values().to_numpy()})
    for direction, column in [("backward", "s_since_toilet"), ("forward", "s_until_toilet")]:
        nearest = pd.merge_asof(ev[["start"]], toilets, left_on="start", right_on="toilet", direction=direction)
        ev[column] = (nearest.start - nearest.toilet).abs().dt.total_seconds().to_numpy()

    ev["events_last_hour"] = (
        pd.Series(1, index=ev.start).rolling("1h", closed="left").sum().fillna(0).to_numpy()
    )
    return ev


def feature_columns(events: pd.DataFrame) -> list[str]:
    excluded = {"start", "end", "n_bins", "label", "purity", "layer", "n_layers"}
    excluded |= {c for c in events.columns if c.startswith("hz_")}
    return [c for c in events.select_dtypes("number").columns if c not in excluded]


def label_events(truth: pd.DataFrame, event_id: pd.Series) -> pd.DataFrame:
    """Ground-truth label = category that used most of the event's volume. Purity < 1 means overlap."""
    per_event = truth.groupby(event_id).sum()
    return pd.DataFrame({
        "label": per_event.idxmax(axis=1),
        "purity": per_event.max(axis=1) / per_event.sum(axis=1),
    })


def allocate(flow: pd.Series, event_id: pd.Series, labels: pd.Series, categories: list[str]) -> pd.DataFrame:
    """Give each event's whole volume to its predicted category."""
    label_per_bin = event_id.map(labels)
    one_hot = pd.get_dummies(label_per_bin).reindex(columns=categories, fill_value=False).astype(float)
    return one_hot.mul(flow, axis=0)
