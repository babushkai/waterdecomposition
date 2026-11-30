"""Load the WEUSEDTO dataset and turn it into a smart-meter style aggregate plus ground truth.

WEUSEDTO (Di Mauro et al., SoftwareX 2022, CC BY 4.0) monitors every water fixture of one apartment in
Naples with its own flow sensor. Summing the fixtures gives what a household meter would see, and the
fixture series are the ground truth that a disaggregation algorithm should recover.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/AnnaDiMauro/WEUSEDTO-Data/main/Dataset/"

CATEGORIES = ["shower", "toilet", "kitchen", "washbasin", "bidet", "laundry"]

# Fixtures logged as raw flow samples: fixture -> (file, category)
FLOW_FEEDS = {
    "shower": ("feed_Shower.MYD.csv", "shower"),
    "bidet": ("feed_Bidet.MYD.csv", "bidet"),
    "washbasin": ("feed_Washbasin.MYD.csv", "washbasin"),
    "kitchen_faucet": ("feed_Kitchenfaucet.MYD.csv", "kitchen"),
    "washing_machine": ("feed_Washingmachine.MYD.csv", "laundry"),
}
# Fixtures logged as (start, flow, end) events with a constant nominal flow
EVENT_LOGS = {
    "toilet": ("feed.Toilet.csv", "toilet"),
    "dishwasher": ("feed_Dishwasher30.MYD.csv", "kitchen"),
}
WHOLE_HOUSE = "feed_WholeHouse.MYD.csv"

# A day is usable only if every tap sensor was alive (it sends a heartbeat every ~5 min when idle)
TAP_SENSORS = ["shower", "bidet", "washbasin", "kitchen_faucet"]


@dataclass
class WaterData:
    fixtures: pd.DataFrame       # true volume per fixture, mL per bin
    truth: pd.DataFrame          # true volume per category, mL per bin
    aggregate: pd.Series         # total volume per bin: the only thing a meter sees
    event_logs: dict[str, pd.DataFrame]
    bin_seconds: int


def download(data_dir: str | Path = "data/weusedto") -> Path:
    """Fetch the raw CSVs from GitHub once and cache them locally."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = [f for f, _ in FLOW_FEEDS.values()] + [f for f, _ in EVENT_LOGS.values()] + [WHOLE_HOUSE]
    for name in files:
        if not (data_dir / name).exists():
            urllib.request.urlretrieve(BASE_URL + name, data_dir / name)
    return data_dir


def read_flow_feed(path: Path) -> pd.Series:
    """Flow samples in mL/s. The sensor reports at 1 Hz while water runs, and a 0 heartbeat otherwise."""
    df = pd.read_csv(path, sep=r"[ ,]+", engine="python", header=None, names=["time", "flow"])
    df = df[pd.to_numeric(df.time, errors="coerce").notna()].astype(float)   # drop header rows
    df = df[df.time > 1.5e9]                                                  # drop a stray 1970 timestamp
    flow = pd.Series(df.flow.clip(lower=0).to_numpy(), index=pd.to_datetime(df.time, unit="s"), name="flow")
    return flow[~flow.index.duplicated()].sort_index()


def read_event_log(path: Path) -> pd.DataFrame:
    """Events with columns start, end (timestamps) and flow (mL/s)."""
    df = pd.read_csv(path, sep=" ")
    return pd.DataFrame({
        "start": pd.to_datetime(df.iloc[:, 0], unit="s"),
        "end": pd.to_datetime(df.iloc[:, 2], unit="s"),
        "flow": df.iloc[:, 1].astype(float),
    })


def read_whole_house(path: Path) -> pd.Series:
    df = pd.read_csv(path, sep=" ", header=None, names=["time", "value"])
    return pd.Series(df.value.to_numpy(), index=pd.to_datetime(df.time, unit="s"), name="whole_house").sort_index()


def flow_to_volume(flow: pd.Series, freq: str, max_hold_s: float = 3) -> pd.Series:
    """Integrate flow samples into volume per bin (mL).

    Each sample counts until the next one, capped at `max_hold_s`, so the long gap before a heartbeat
    is never integrated as flow.
    """
    hold_s = flow.index.to_series().diff().shift(-1).dt.total_seconds().clip(upper=max_hold_s).fillna(1)
    return (flow * hold_s).resample(freq).sum()


def event_log_to_volume(log: pd.DataFrame, freq: str) -> pd.Series:
    """Render constant-flow events as a 1 s flow series, then sum it into bins (mL)."""
    per_second = [
        pd.Series(event.flow, index=pd.date_range(event.start, event.end, freq="1s", inclusive="left"))
        for event in log.itertuples()
    ]
    return pd.concat(per_second).resample(freq).sum()


def valid_days(feeds: dict[str, pd.Series], min_rows_per_day: int = 200) -> pd.DatetimeIndex:
    rows = pd.DataFrame({name: flow.resample("D").size() for name, flow in feeds.items()}).fillna(0)
    return rows.index[(rows >= min_rows_per_day).all(axis=1)]


def load_weusedto(data_dir: str | Path = "data/weusedto", bin_seconds: int = 10) -> WaterData:
    """Build the aggregate meter signal and per-fixture / per-category ground truth on a regular grid."""
    data_dir = download(data_dir)
    freq = f"{bin_seconds}s"

    feeds = {name: read_flow_feed(data_dir / f) for name, (f, _) in FLOW_FEEDS.items()}
    logs = {name: read_event_log(data_dir / f) for name, (f, _) in EVENT_LOGS.items()}

    days = valid_days({name: feeds[name] for name in TAP_SENSORS})
    grid = pd.date_range(days.min(), days.max() + pd.Timedelta("1D"), freq=freq, inclusive="left")
    grid = grid[grid.normalize().isin(days)]

    volumes = {name: flow_to_volume(flow, freq) for name, flow in feeds.items()}
    volumes |= {name: event_log_to_volume(log, freq) for name, log in logs.items()}
    fixtures = pd.DataFrame({name: v.reindex(grid, fill_value=0.0) for name, v in volumes.items()})

    category_of = {name: cat for name, (_, cat) in (FLOW_FEEDS | EVENT_LOGS).items()}
    truth = fixtures.rename(columns=category_of).T.groupby(level=0).sum().T[CATEGORIES]
    return WaterData(fixtures, truth, truth.sum(axis=1).rename("aggregate"), logs, bin_seconds)


def load_1hz_aggregate(data_dir: str | Path = "data/weusedto") -> pd.Series:
    """The meter signal at the sensors' native 1 s resolution (mL/s). Idle seconds are left out to save memory."""
    data_dir = download(data_dir)
    parts = []
    for file, _ in FLOW_FEEDS.values():
        flow = read_flow_feed(data_dir / file)
        hold_s = flow.index.to_series().diff().shift(-1).dt.total_seconds().clip(upper=3).fillna(1)
        volume = flow * hold_s
        parts.append(volume[volume > 0])
    for file, _ in EVENT_LOGS.values():
        log = read_event_log(data_dir / file)
        parts += [pd.Series(e.flow, index=pd.date_range(e.start, e.end, freq="1s", inclusive="left")) for e in log.itertuples()]
    flow_1s = pd.concat(parts)
    return flow_1s.groupby(flow_1s.index.floor("1s")).sum().rename("flow_1s")
