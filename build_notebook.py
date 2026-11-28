"""Generates water_disaggregation.ipynb. Run: .venv/bin/python build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Disaggregating household water use into end-use categories

**Goal.** A smart water meter records one number: total household flow $Q(t)$. We want to split it into
end-use categories (shower, toilet, kitchen, washbasin, bidet, laundry):

$$Q(t) \;=\; \sum_{k \in \text{categories}} q_k(t) \;+\; \varepsilon(t), \qquad q_k(t) \ge 0$$

This is the water version of non-intrusive load monitoring (NILM). It is under-determined: one equation, $K$
unknowns per time step. So the decomposition has to come from *historical data*, meaning the flow signatures each
fixture leaves (flow rate, duration, volume, shape, time of day, what happened just before and after).

**Approach.**
1. Use **real, labelled, fixture-level data** (WEUSEDTO, Naples, Italy). Each fixture had its own 1 Hz flow sensor.
2. Build the meter-level aggregate $Q(t)$ at 10 s resolution, a typical smart-meter logging interval, and keep
   the true per-category $q_k(t)$ as ground truth.
3. **Train on 2019, test on 2020** (a different year, out of sample), and compare three algorithms:
   * **Baseline:** split each time step's volume by the hour-of-day category shares learned from 2019.
   * **Method A, event classification:** segment $Q(t)$ into usage events, compute shape, timing and context
     features, then classify each event with gradient-boosted trees.
   * **Method B, hybrid template subtraction + classification:** first detect and subtract fixtures with a
     fixed, learnt flow template (toilet cistern refill, dishwasher). These often overlap other uses. Then
     classify the remaining events with Method A.
4. Evaluate with the standard NILM *Estimation Accuracy* and per-category volume errors, then produce the
   category breakdown.
""")

md(r"""
## 1. Data sources

| Dataset | Real or synthetic | Resolution | Labels | Access | Used here |
|---|---|---|---|---|---|
| **WEUSEDTO**, Water End USE Dataset and TOols (Di Mauro, Venticinque, Santonastaso, Di Nardo, *SoftwareX*, 2022). [Data repo](https://github.com/AnnaDiMauro/WEUSEDTO-Data), [tools](https://github.com/Water-End-Use-Dataset-Tools/WEUSEDTO), [paper](https://doaj.org/article/e179d8be4b204b3ebf98a9526a8e2be3) | **Real.** One apartment in Naples, 1 occupant, 7 fixtures, 2019–2020 | 1 s per fixture, 10 s whole-house | Per fixture (shower, toilet, bidet, washbasin, kitchen faucet, dishwasher, washing machine) | Open, CC BY 4.0 | **Yes** |
| Stillwell lab, Univ. of Illinois: labelled residential end-use data ([lab data page](https://stillwell.cee.illinois.edu/data/), hosted on HydroShare) | Real, 1 test home in central Illinois (plus synthetic variants) | 1 s | Ground-truthed end uses | Open | Good second home to test transfer |
| KIOS Water-Usage-Dataset ([GitHub](https://github.com/KIOS-Research/Water-Usage-Dataset); Pavlou et al., *J. Hydroinformatics*) | **Synthetic**, generated with STREaM (Cominola et al., 2018) | 10 s | 5 appliances | Open | No (not real data) |
| Residential End Uses of Water v2, REU2016 (Water Research Foundation; DeOreo et al., 2016) | Real flow traces, several hundred North American homes | ~10 s flow-trace logging | Trace-Wizard labelled | Licensed, not open | No |
| South-East Queensland REUS (Smart Water Research Centre, Griffith Univ.) | Real | High resolution | Labelled | Restricted to the research community | No |

**Method literature this notebook draws on:** Hart (1992), the original NILM formulation. Cominola et al. (2015),
*Environmental Modelling & Software*, a review of smart-meter end-use disaggregation. Nguyen, Stewart & Zhang
(2013), *Autoflow* (HMM + ANN + DTW event classification). Pastor-Jabaloyes, Arregui & Cobacho (2018), *Water*,
soft-computing end-use disaggregation. Zhang et al. (2018), *sequence-to-point* NILM.
""")

md(r"""
## 2. Setup and download
The raw CSVs (~11 MB) are fetched from the WEUSEDTO-Data GitHub repo on first run and cached in `data/weusedto/`.
""")
code(r"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # sklearn's HistGradientBoosting is much faster single-threaded on macOS

import time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

pd.set_option("display.precision", 3)
DATA = Path("data/weusedto"); DATA.mkdir(parents=True, exist_ok=True)
BASE = "https://raw.githubusercontent.com/AnnaDiMauro/WEUSEDTO-Data/main/Dataset/"
FILES = ["feed_Shower.MYD.csv", "feed_Bidet.MYD.csv", "feed_Washbasin.MYD.csv", "feed_Kitchenfaucet.MYD.csv",
         "feed_Washingmachine.MYD.csv", "feed.Toilet.csv", "feed_Dishwasher30.MYD.csv", "feed_WholeHouse.MYD.csv"]
for f in FILES:
    if not (DATA / f).exists():
        print("downloading", f); urllib.request.urlretrieve(BASE + f, DATA / f)

# Categorical colours (validated palette, fixed order: one colour per category, never re-cycled)
CATS = ["shower", "toilet", "kitchen", "washbasin", "bidet", "laundry"]
COL = dict(zip(CATS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#333333", "xtick.color": "#666666",
                     "ytick.color": "#666666", "legend.frameon": False})
""")

md(r"""
## 3. Load the raw sensor feeds

* **Tap-type fixtures** (shower, bidet, washbasin, kitchen faucet, washing machine) are logged as `(epoch, flow)`
  rows. While water flows the sensor reports at 1 Hz. When idle it sends a heartbeat of `0` every ~300 s.
  Flow is in **mL/s**; the WEUSEDTO tools integrate `flow × Δt` to get volume.
* **Toilet and dishwasher** are logged as events `(start, flow, end)` at a constant nominal flow
  (toilet: 12 mL/s for 360 s, about 4.3 L per flush).
""")
code(r"""
FEEDS  = {"shower": ("feed_Shower.MYD.csv", "shower"), "bidet": ("feed_Bidet.MYD.csv", "bidet"),
          "washbasin": ("feed_Washbasin.MYD.csv", "washbasin"), "kitchenfaucet": ("feed_Kitchenfaucet.MYD.csv", "kitchen"),
          "washingmachine": ("feed_Washingmachine.MYD.csv", "laundry")}
EVENTS = {"toilet": ("feed.Toilet.csv", "toilet"), "dishwasher": ("feed_Dishwasher30.MYD.csv", "kitchen")}
FIX2CAT = {**{k: c for k, (_, c) in FEEDS.items()}, **{k: c for k, (_, c) in EVENTS.items()}}

def load_feed(fname):
    df = pd.read_csv(DATA / fname, sep=r"[ ,]+", engine="python", header=None)          # files mix ',' and ' ' separators
    df = df[pd.to_numeric(df[0], errors="coerce").notna()].iloc[:, :2].astype(float)    # drop header rows
    df.columns = ["t", "q"]
    df = df[df.t > 1.5e9].sort_values("t").drop_duplicates("t").reset_index(drop=True)  # drop a stray 1970 timestamp
    df["q"] = df.q.clip(lower=0)
    return df

def load_events(fname):
    df = pd.read_csv(DATA / fname, sep=" ", header=0); df.columns = ["start", "q", "end"]
    return df.astype(float)

raw = {k: load_feed(f) for k, (f, _) in FEEDS.items()}
evs = {k: load_events(f) for k, (f, _) in EVENTS.items()}
pd.DataFrame({k: {"rows": len(v), "from": pd.to_datetime(v.t.min(), unit="s").date(), "to": pd.to_datetime(v.t.max(), unit="s").date()}
              for k, v in raw.items()} | {k: {"rows": len(v), "from": pd.to_datetime(v.start.min(), unit="s").date(),
              "to": pd.to_datetime(v.start.max(), unit="s").date()} for k, v in evs.items()}).T
""")

md(r"""
### 3.1 Sanity check: can we use the dataset's whole-house meter as the aggregate?
WEUSEDTO also ships a whole-house ultrasonic (LoRa) meter feed. Before relying on it, compare it with the sum of
the fixture sensors over the window where both are active (27–30 Aug 2020).
""")
code(r"""
wh = load_feed("feed_WholeHouse.MYD.csv")
wh_raw = pd.read_csv(DATA / "feed_WholeHouse.MYD.csv", sep=" ", header=None, names=["t", "q"])
print("whole-house value range:", wh_raw.q.min(), "to", wh_raw.q.max(), "| negative rows:", (wh_raw.q < 0).sum())

t0, t1 = 1598540000, wh.t.max()
idx_min = pd.date_range(pd.to_datetime(t0, unit="s").floor("min"), pd.to_datetime(t1, unit="s").ceil("min"), freq="1min")
def per_min(df):
    s = df[(df.t >= t0) & (df.t <= t1)]
    return s.set_index(pd.to_datetime(s.t, unit="s")).q.resample("1min").sum().reindex(idx_min, fill_value=0)
fix_sum = sum(per_min(v) for v in raw.values()) / 1000        # L per minute
w_ = wh_raw[wh_raw.t >= t0]
wh_min = pd.Series(w_.q.values, index=pd.to_datetime(w_.t, unit="s")).resample("1min").mean().reindex(idx_min)
print("Pearson r (fixture sum vs whole-house):", round(fix_sum.corr(wh_min), 3))

fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
ax[0].plot(fix_sum.index, fix_sum, lw=1, color="#257de0"); ax[0].set_ylabel("L/min"); ax[0].set_title("Sum of fixture sensors", loc="left")
ax[1].plot(wh_min.index, wh_min, lw=1, color="#666666"); ax[1].set_ylabel("raw units"); ax[1].set_title("Whole-house meter feed (raw)", loc="left")
plt.tight_layout(); plt.show()
""")
md(r"""
**Finding.** The whole-house feed holds values around $10^8$, including negatives. It is active only when no
fixture is, and it has essentially zero correlation with the fixture sum. In this release it is not a usable
flow signal (most likely an encoding or transmission fault in the LoRa meter).

So we **build the aggregate from the real fixture sensors**: $Q(t)=\sum_k q_k(t)$. This is standard practice for
NILM benchmarks built on sub-metered data (e.g. REDD/UK-DALE in electricity). Every signature in it is real
measured usage, and the ground truth is exact, so errors can be scored precisely.
""")

md(r"""
## 4. Build the 10-second aggregate and the ground truth
* Keep only **valid days**: days where all four tap sensors sent heartbeats (≥ 200 rows/day), so a silent sensor
  is never mistaken for "no use".
* Each 1 Hz sample represents flow for up to 3 s (this guards against sparse samples after heartbeat gaps).
  Samples are summed into 10 s bins (mL per bin).
* Toilet and dishwasher events are rendered as their constant-flow rectangles.
""")
code(r"""
BIN, HOLD = 10, 3
def daily_rows(df): return pd.to_datetime(df.t, unit="s").dt.floor("D").value_counts()
alive = pd.concat({k: daily_rows(raw[k]) for k in ["shower", "bidet", "washbasin", "kitchenfaucet"]}, axis=1, sort=True).fillna(0)
valid_days = alive.index[(alive >= 200).all(axis=1)].sort_values()

start = int(valid_days.min().timestamp()); end = int((valid_days.max() + pd.Timedelta("1D")).timestamp())
nb = (end - start) // BIN
bins = {}
for k, df in raw.items():
    t, q = df.t.values, df.q.values
    vol = q * np.minimum(np.diff(t, append=t[-1] + 1), HOLD)              # mL
    b = ((t - start) // BIN).astype(int); m = (b >= 0) & (b < nb) & (vol > 0)
    bins[k] = np.bincount(b[m], weights=vol[m], minlength=nb)
for k, df in evs.items():
    arr = np.zeros(nb)
    for s, q, e in df.itertuples(index=False):
        bs, be = int((s - start) // BIN), int((e - start) // BIN)
        if be >= 0 and bs < nb: arr[max(bs, 0):min(be, nb)] += q * BIN
    bins[k] = arr

idx = pd.date_range(pd.Timestamp(start, unit="s"), periods=nb, freq=f"{BIN}s")
FX = pd.DataFrame(bins, index=idx)
FX = FX[FX.index.floor("D").isin(valid_days)]                          # fixture-level truth (mL / 10 s)
Y  = FX.T.groupby(FIX2CAT).sum().T[CATS]                                # category-level truth
Q  = Y.sum(axis=1)                                                      # the AGGREGATE the algorithm sees
Yv, a = Y.values, Q.values

TEST_FROM = "2020-01-01"
is_test = Y.index >= TEST_FROM
print(f"{len(valid_days)} valid days ({(valid_days < TEST_FROM).sum()} train in 2019, {(valid_days >= TEST_FROM).sum()} test in 2020)")
print(f"{len(Q):,} bins, {(a > 0).sum():,} with flow; total {a.sum()/1e6:.1f} m³; mean {a.sum()/1000/len(valid_days):.0f} L/day")
(Y.sum() / Y.sum().sum()).rename("true volume share").to_frame().T
""")

md("## 5. Exploratory analysis: what does each end use look like?")
code(r"""
def stack_plot(ax, frame, title):
    x = frame.index; base = np.zeros(len(frame))
    for c in CATS:
        v = frame[c].values * 6 / 1000                                    # mL/10 s  ->  L/min
        ax.fill_between(x, base, base + v, step="post", color=COL[c], lw=0, label=c); base = base + v
    ax.set_ylabel("L/min"); ax.set_title(title, loc="left")

day = "2020-09-15"
fig, ax = plt.subplots(figsize=(12, 3.2))
stack_plot(ax, Y.loc[day], f"Ground truth decomposition, {day} (aggregate = top edge)")
ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.15)); plt.tight_layout(); plt.show()
""")
code(r"""
# Hourly usage profile per category (training year): when is each fixture used?
tr_bins = ~is_test
prof = pd.DataFrame(Yv[tr_bins], columns=CATS).groupby(Y.index.hour[tr_bins]).sum() / 1000 / (valid_days < TEST_FROM).sum()
fig, axs = plt.subplots(1, 6, figsize=(14, 2.4), sharey=True)
for ax, c in zip(axs, CATS):
    ax.bar(prof.index, prof[c], color=COL[c], width=0.8); ax.set_title(c, loc="left"); ax.set_xticks([0, 6, 12, 18])
axs[0].set_ylabel("L per day, by hour"); fig.suptitle("When each end use happens (2019)", x=0.01, ha="left"); plt.tight_layout(); plt.show()
""")

md(r"""
### 5.1 Event segmentation
An *event* is a contiguous run of bins with $Q > 20$ mL/10 s (~0.12 L/min), allowing gaps of up to 2 bins (20 s).
Each event gets a label: the category that contributed most of its true volume. *Purity* is that category's share
of the volume; purity < 1 means fixtures overlapped.
""")
code(r"""
THR, GAP = 20, 2
def segment(x, thr=THR, gap=GAP):
    on = np.flatnonzero(x > thr)
    if len(on) == 0: return np.array([], int), np.array([], int)
    brk = np.flatnonzero(np.diff(on) > gap + 1)
    return on[np.r_[0, brk + 1]], on[np.r_[brk, len(on) - 1]] + 1      # start, end (exclusive)

hours = (Y.index.hour + Y.index.minute / 60).values
dow = Y.index.day_of_week.values
def to_sec(ix): return ((ix - pd.Timestamp(0)) / pd.Timedelta("1s")).values
tsec = to_sec(Y.index)

def event_features(x, starts, ends):
    rows = []
    for s, e in zip(starts, ends):
        f = x[s:e] * 6 / 1000                                             # L/min
        d = np.diff(f) if len(f) > 1 else np.zeros(1)
        rows.append(dict(dur_s=(e - s) * BIN, vol_L=f.sum() / 6, q_mean=f.mean(), q_max=f.max(), q_std=f.std(),
                         q_med=np.median(f), q_p10=np.percentile(f, 10), q_p90=np.percentile(f, 90),
                         cv=f.std() / (f.mean() + 1e-9), n_steps=int((np.abs(d) > 0.5).sum()), max_rise=d.max(),
                         max_fall=d.min(), plateau=(np.abs(d) < 0.2).mean(), peak_pos=np.argmax(f) / max(len(f) - 1, 1),
                         hour_sin=np.sin(2 * np.pi * hours[s] / 24), hour_cos=np.cos(2 * np.pi * hours[s] / 24), dow=dow[s]))
    return pd.DataFrame(rows)

def context_features(E, starts, ends, toilet_starts=None):
    # Neighbouring events carry information, e.g. bidet/washbasin use clusters right after a toilet flush.
    E = E.copy(); st, en = tsec[starts], tsec[ends - 1]
    E["gap_prev"] = np.log1p(np.r_[1e6, st[1:] - en[:-1]]); E["gap_next"] = np.log1p(np.r_[st[1:] - en[:-1], 1e6])
    for c in ["dur_s", "vol_L", "q_mean", "q_max"]:
        E[f"prev_{c}"] = E[c].shift(1).fillna(-1); E[f"next_{c}"] = E[c].shift(-1).fillna(-1)
    if toilet_starts is None:                                             # crude proxy: long, flat, low-flow event
        toilet_starts = st[((E.dur_s >= 300) & (E.q_std < 0.15)).values]
    tt = np.sort(toilet_starts)
    if len(tt):
        j = np.searchsorted(tt, st)
        dprev = st - tt[np.clip(j - 1, 0, len(tt) - 1)]; dnext = tt[np.clip(j, 0, len(tt) - 1)] - st
        E["since_toilet"] = np.log1p(np.where(dprev >= 0, dprev, 1e6)); E["until_toilet"] = np.log1p(np.where(dnext >= 0, dnext, 1e6))
    else:
        E["since_toilet"] = E["until_toilet"] = np.log1p(1e6)
    E["n_events_1h"] = np.searchsorted(st, st) - np.searchsorted(st, st - 3600)
    return E

def label_events(truth, starts, ends):
    V = np.array([truth[s:e].sum(0) for s, e in zip(starts, ends)])
    return np.array(CATS)[V.argmax(1)], V.max(1) / np.maximum(V.sum(1), 1e-9)

starts, ends = segment(a)
E = context_features(event_features(a, starts, ends), starts, ends)
E["label"], E["purity"] = label_events(Yv, starts, ends)
E["test"] = Y.index[starts] >= TEST_FROM
FEAT = [c for c in E.columns if c not in ("label", "purity", "test")]
print(f"{len(E):,} events ({(~E.test).sum():,} train / {E.test.sum():,} test); they hold {a[np.concatenate([np.arange(s,e) for s,e in zip(starts,ends)])].sum()/a.sum():.1%} of all volume")
E.groupby("label").agg(events=("vol_L", "size"), median_vol_L=("vol_L", "median"), median_dur_s=("dur_s", "median"),
                       median_flow_Lmin=("q_mean", "median"), mean_purity=("purity", "mean")).loc[CATS]
""")
code(r"""
# Signature space: duration vs mean flow, one small multiple per category (training events, all others in grey)
tr = E[~E.test]
fig, axs = plt.subplots(1, 6, figsize=(15, 2.8), sharex=True, sharey=True)
for ax, c in zip(axs, CATS):
    ax.scatter(tr.dur_s, tr.q_mean, s=4, color="#cccccc", lw=0)
    m = tr.label == c
    ax.scatter(tr.dur_s[m], tr.q_mean[m], s=8, color=COL[c], lw=0); ax.set_title(f"{c} (n={m.sum()})", loc="left")
    ax.set_xscale("log"); ax.set_yscale("log")
axs[0].set_ylabel("mean flow (L/min)"); [ax.set_xlabel("duration (s)") for ax in axs]
plt.tight_layout(); plt.show()
""")
md(r"""
Shower (long, high flow), toilet (exactly 360 s at 0.72 L/min) and laundry (repeated short high-flow fills) separate
cleanly. The **three taps (kitchen, washbasin, bidet) overlap heavily** in duration and flow: they are the same kind
of fixture. Telling them apart needs time-of-day and context, and is the hard part of the problem.
""")

md(r"""
## 6. Evaluation metric
NILM **Estimation Accuracy** (Kolter & Johnson, 2011), per category $k$ and overall:
$$\mathrm{EA}_k = 1 - \frac{\sum_t |\hat q_k(t) - q_k(t)|}{2\sum_t q_k(t)}, \qquad
\mathrm{EA} = 1 - \frac{\sum_{t,k} |\hat q_k(t) - q_k(t)|}{2\sum_{t,k} q_k(t)}$$
1 is perfect. Assigning every litre to the wrong category scores 0. Category scores can go negative when a method
over-assigns a lot of volume to a small category. Every method below **conserves volume**: $\sum_k \hat q_k(t) = Q(t)$.
""")
code(r"""
def ea(pred, true):
    per = 1 - np.abs(pred - true).sum(0) / (2 * true.sum(0))
    return 1 - np.abs(pred - true).sum() / (2 * true.sum()), dict(zip(CATS, per))

# Hour-of-day prior from 2019: used as the baseline AND to place leftover sub-threshold volume in every method
Hshare = pd.DataFrame(Yv[~is_test], columns=CATS).groupby(Y.index.hour[~is_test]).sum()
Hshare = Hshare.div(Hshare.sum(axis=1), axis=0).reindex(range(24)).fillna(1 / len(CATS)).values
prior = Hshare[Y.index.hour]

def fill_leftover(A):
    left = np.clip(a - A.sum(1), 0, None)
    return A + left[:, None] * prior

results = {}
A0 = a[:, None] * prior
results["Baseline: hour-of-day prior"] = A0
print("Baseline EA (test 2020): %.3f" % ea(A0[is_test], Yv[is_test])[0])
""")

md(r"""
## 7. Method A: event classification with gradient-boosted trees
Features per event: shape (duration, volume, flow percentiles, variability, number of flow steps, rise and fall
rates, plateau fraction), timing (hour, weekday), and context (gaps to and features of the neighbouring events,
time since and until a toilet-like event, activity in the last hour). Classifier: `HistGradientBoostingClassifier`
with class-balanced weights. All of an event's volume goes to its predicted category.
""")
code(r"""
def fit_clf(X, y):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(X, y)

def alloc_events(x, starts, ends, labels, n):
    A = np.zeros((n, len(CATS))); ci = {c: i for i, c in enumerate(CATS)}
    for s, e, l in zip(starts, ends, labels): A[s:e, ci[l]] += x[s:e]
    return A

t = time.time()
clfA = fit_clf(E.loc[~E.test, FEAT], E.loc[~E.test, "label"])
E["pred_A"] = clfA.predict(E[FEAT])
AA = fill_leftover(alloc_events(a, starts, ends, E.pred_A, len(a)))
results["A: event classifier"] = AA
print(f"trained in {time.time()-t:.1f}s | test EA = {ea(AA[is_test], Yv[is_test])[0]:.3f}\n")
print(classification_report(E.loc[E.test, "label"], E.loc[E.test, "pred_A"], labels=CATS, digits=3))
""")

md(r"""
## 8. Method B: hybrid template subtraction + classification
Method A's weakness is **overlap**. A toilet cistern refills for 6 minutes, and the occupant often runs the
washbasin or bidet during that time. A single label per event then gives the whole merged event to one fixture.

Some fixtures have a **fixed, learnable flow template**: a constant-flow plateau of known level and length. Method B:
1. **Learn templates** from the 2019 data (median level and duration of toilet and dishwasher events).
2. **Detect** each template in $Q(t)$ with a sliding window. A window qualifies if the aggregate never drops below
   the template level, and at least 50% of its bins sit on that level (±5%). Other fixtures may run on top for
   the rest of the window. Selection is greedy and non-overlapping.
3. **Subtract** the detected template volume and attribute it to its category.
4. **Re-segment the residual** and classify its events with the Method A feature set. The classifier is retrained
   on 2019 residual events, using the detected toilets as the "since toilet" context.

Step 2 is a constrained matching (pattern-recognition) step. Step 4 is the learned step. Together they resolve many
overlaps that a single label per event cannot.
""")
code(r"""
def learn_template(df_ev, train_end=TEST_FROM):
    d = df_ev[pd.to_datetime(df_ev.start, unit="s") < train_end]
    return float(np.median(d.q) * BIN), int(round(np.median(d.end - d.start) / BIN))   # (mL per bin, length in bins)

TEMPLATES = {"toilet": ("toilet", *learn_template(evs["toilet"])), "dishwasher": ("kitchen", *learn_template(evs["dishwasher"]))}
print({k: f"{lvl*6/1000:.2f} L/min for {L*BIN}s" for k, (_, lvl, L) in TEMPLATES.items()})

def detect_template(x, level, L, tol=0.05, on_frac=0.5):
    core = L - 1                                     # a start that is not bin-aligned leaves two partial edge bins
    W = sliding_window_view(x, core)
    ok = (W.min(1) >= level * (1 - tol)) & ((np.abs(W - level) <= level * tol).mean(1) >= on_frac)
    hits, last = [], -1
    for i in np.flatnonzero(ok):
        if i >= last: hits.append(i); last = i + core + 1
    return np.array(hits, int)

def subtract_templates(x):
    r, A, found = x.astype(float).copy(), np.zeros((len(x), len(CATS))), {}
    for name, (cat, level, L) in TEMPLATES.items():
        hits = detect_template(r, level, L); found[name] = hits; k = CATS.index(cat)
        for i in hits:
            core = slice(i, i + L - 1)
            take = np.minimum(r[core], level); r[core] -= take; A[core, k] += take
            rem = level                                              # remaining one bin's worth, split over the two edges
            for j in (i - 1, i + L - 1):
                if 0 <= j < len(r):
                    t_ = min(r[j], rem / 2); r[j] -= t_; A[j, k] += t_
    return r, A, found

t = time.time()
resid, A_tmpl, found = subtract_templates(a)
print(f"template pass: {time.time()-t:.1f}s; detected {len(found['toilet'])} toilet flushes, {len(found['dishwasher'])} dishwasher cycles")

# detection quality vs. the real toilet log (a hit is correct if it starts within 20 s of a logged flush)
true_st = ((evs["toilet"].start.values - start) // BIN).astype(int)
binno = ((tsec - start) // BIN).astype(int)                         # bin number of each row of Y (sorted, unique)
j = np.clip(np.searchsorted(binno, true_st), 0, len(binno) - 1)
true_pos = np.unique(j[binno[j] == true_st])                         # logged flushes that fall on valid days
hit = found["toilet"]
for name, m_hit, m_true in [("train 2019", ~is_test[hit], ~is_test[true_pos]), ("test 2020", is_test[hit], is_test[true_pos])]:
    h, tp_ = hit[m_hit], true_pos[m_true]
    j = np.searchsorted(tp_, h); dmin = np.minimum(np.abs(h - tp_[np.clip(j, 0, len(tp_)-1)]), np.abs(h - tp_[np.clip(j-1, 0, len(tp_)-1)]))
    tp = (dmin <= 2).sum()
    print(f"toilet detector {name}: precision {tp/len(h):.3f}, recall {tp/len(tp_):.3f}  ({len(tp_)} logged flushes)")
""")
code(r"""
# Residual events: label = category holding most of the TRUE volume left after the template step
truth_left = np.clip(Yv - A_tmpl, 0, None)
rs, re_ = segment(resid)
ER = context_features(event_features(resid, rs, re_), rs, re_, toilet_starts=tsec[found["toilet"]])
ER["label"], ER["purity"] = label_events(truth_left, rs, re_)
ER["test"] = Y.index[rs] >= TEST_FROM

clfB = fit_clf(ER.loc[~ER.test, FEAT], ER.loc[~ER.test, "label"])
ER["pred_B"] = clfB.predict(ER[FEAT])
AB = fill_leftover(A_tmpl + alloc_events(resid, rs, re_, ER.pred_B, len(a)))
results["B: templates + classifier"] = AB
print(f"test EA = {ea(AB[is_test], Yv[is_test])[0]:.3f}\n")
print("Residual-event classification, test 2020:")
print(classification_report(ER.loc[ER.test, "label"], ER.loc[ER.test, "pred_B"], labels=[c for c in CATS if c in set(ER.label)], digits=3, zero_division=0))
""")

md(r"""
## 9. Hidden Markov models
Two ways to bring an HMM to this problem, at two levels of granularity:

* **Method C: Factorial HMM (FHMM)** at the 10-second level. This is the classic NILM model (Kolter & Johnson,
  2012; Kim et al., 2011). Each category $k$ is its own Markov chain with hidden states
  $s_k(t) \in \{\text{off}, \text{on}_1, \dots\}$. The meter observes the **sum**:
  $$Q(t) \sim \mathcal N\Big(\textstyle\sum_k \mu_{k,s_k(t)},\; \sum_k \sigma^2_{k,s_k(t)} + \sigma_0^2\Big), \qquad
  P\big(s(t)\mid s(t-1)\big) = \prod_k A_k\big(s_k(t-1), s_k(t)\big)$$
  It is fully generative, and overlapping uses are handled natively: two chains can be "on" at once.
* **Method D: event-sequence HMM on top of Method B.** Hidden state = category of each usage event; transitions =
  how the occupant's uses follow one another. Emissions come from the Method B classifier (a *hybrid*
  discriminative/HMM model, as in hybrid ANN-HMM speech recognisers).
""")

md(r"""
### 9.1 Method C: Factorial HMM
**Learning** (2019 sub-metered data only). For each category, the "on" flow levels are found with 1-D k-means on
its non-zero 10 s volumes. Every bin is assigned to off or its nearest level. Each transition matrix $A_k$ is
estimated by counting state-to-state moves (Laplace smoothed). Each state's emission mean and std come from the
bins assigned to it.

**Inference.** Exact joint Viterbi over all $\prod_k n_k = 324$ joint states. Because the transition factorises
over chains, the max over previous states can be taken **one chain at a time**: cost
$O(T \cdot \prod_k n_k \cdot \sum_k n_k)$ instead of $O(T \cdot (\prod_k n_k)^2)$. Between usage events the house is
idle, so each event is decoded independently, starting and ending all-off. Each chain's share of a bin follows its
decoded state means, rescaled so the shares sum to the observed $Q(t)$.
""")
code(r"""
from sklearn.cluster import KMeans

N_ON = {"shower": 2, "toilet": 1, "kitchen": 2, "washbasin": 2, "bidet": 1, "laundry": 2}   # "on" levels per chain
OFF_EPS, SIGMA0 = 5.0, 15.0                                                                    # mL per 10 s

def learn_chain(x, n_on):
    nz = x[x > OFF_EPS]
    centers = np.sort(KMeans(n_on, n_init=10, random_state=0).fit(nz[:, None]).cluster_centers_.ravel())
    st = np.zeros(len(x), int); m = x > OFF_EPS
    st[m] = 1 + np.argmin(np.abs(x[m, None] - centers[None]), 1)
    C = np.ones((n_on + 1, n_on + 1)); np.add.at(C, (st[:-1], st[1:]), 1)
    return dict(mu=np.r_[0, centers], sd=np.array([1.0] + [x[st == k].std() + 1 for k in range(1, n_on + 1)]),
                logA=np.log(C / C.sum(1, keepdims=True)), n=n_on + 1)

chains = [learn_chain(Yv[~is_test, k], N_ON[c]) for k, c in enumerate(CATS)]
dims = tuple(ch["n"] for ch in chains)
MU  = sum(np.meshgrid(*[ch["mu"] for ch in chains], indexing="ij"))
VAR = sum(np.meshgrid(*[ch["sd"] ** 2 for ch in chains], indexing="ij")) + SIGMA0 ** 2
pd.DataFrame({c: {"on levels (L/min)": ", ".join(f"{m*6/1000:.2f}" for m in ch["mu"][1:]),
                  "P(stay in each on state)": ", ".join(f"{p:.2f}" for p in np.exp(np.diag(ch["logA"]))[1:])}
              for c, ch in zip(CATS, chains)}).T
""")
code(r"""
def viterbi_fhmm(x):
    # Exact joint Viterbi for the factorial HMM, maximising over previous states chain by chain.
    K = len(chains)
    def log_emis(v): return -0.5 * ((v - MU) ** 2 / VAR + np.log(2 * np.pi * VAR))
    d = np.full(dims, -np.inf); d[(0,) * K] = 0.0; d = d + log_emis(x[0])      # start all-off
    backs = []
    for t in range(1, len(x)):
        bp = []
        for k, ch in enumerate(chains):
            M = np.moveaxis(d, k, -1)[..., :, None] + ch["logA"]                # (..., prev_k, new_k)
            bp.append(np.moveaxis(M.argmax(-2), -1, k)); d = np.moveaxis(M.max(-2), -1, k)
        d = d + log_emis(x[t]); backs.append(bp)
    s = [0] * K; path = [tuple(s)]                                              # end all-off
    for bp in reversed(backs):
        for k in reversed(range(K)): s[k] = bp[k][tuple(s)]
        path.append(tuple(s))
    return np.array(path[::-1])

def fhmm_decompose(x, starts, ends, pad=1):
    A = np.zeros((len(x), len(CATS)))
    for s, e in zip(starts, ends):
        s0, e0 = max(s - pad, 0), min(e + pad, len(x))
        seg = x[s0:e0]; P = viterbi_fhmm(seg)
        means = np.stack([chains[k]["mu"][P[:, k]] for k in range(len(CATS))], 1)
        tot = means.sum(1, keepdims=True)
        A[s0:e0] = np.where(tot > 0, means / np.maximum(tot, 1e-9), 0) * seg[:, None]
    return A

t = time.time()
AC = fill_leftover(fhmm_decompose(a, starts, ends))
results["C: factorial HMM"] = AC
print(f"FHMM decoded {len(starts):,} events in {time.time()-t:.1f}s | test EA = {ea(AC[is_test], Yv[is_test])[0]:.3f}")
# Variant: template subtraction first, then the FHMM on the residual
AC2 = fill_leftover(A_tmpl + fhmm_decompose(resid, rs, re_))
print(f"variant templates + FHMM: test EA = {ea(AC2[is_test], Yv[is_test])[0]:.3f}")
print("per-category EA (FHMM):", {c: round(v, 3) for c, v in ea(AC[is_test], Yv[is_test])[1].items()})
""")
md(r"""
**Reading the FHMM result.** The FHMM gets shower, toilet and laundry largely right: they have distinctive flow
*levels*. It cannot reliably separate kitchen, washbasin and bidet, whose flow levels (0.5–3 L/min) overlap almost
completely. A first-order HMM sees only levels and geometric (memoryless) durations; it has no notion of time of
day or of an event's whole shape. This is the well-known weakness of FHMMs for water end uses. It is also why the
feature-based methods (A, B) win on the taps.
""")

md(r"""
### 9.2 Method D: event-sequence HMM (Viterbi smoothing of Method B)
* **Sequence:** all usage events in time order. Detected template events (toilet, dishwasher) are *observed*
  states, and residual events carry classifier evidence.
* **Transitions:** two matrices learned from 2019's true label sequences. One for events < 15 min apart (behaviour
  within a "session", e.g. toilet → washbasin), one for events further apart.
* **Emissions:** the Method B classifier was trained with balanced class weights, so its output
  $p(y\mid x)$ is proportional to the likelihood $p(x\mid y)$. It can be used directly as an HMM emission score.
* **Decoding:** Viterbi over the whole 2020 event sequence.
""")
code(r"""
ci = {c: i for i, c in enumerate(CATS)}; K = len(CATS)
L_T = {n: L for n, (_, _, L) in TEMPLATES.items()}
SQ = pd.DataFrame([(i, i + L_T["toilet"], "toilet", True) for i in found["toilet"]] +
                  [(i, i + L_T["dishwasher"], "kitchen", True) for i in found["dishwasher"]] +
                  [(s, e, None, False) for s, e in zip(rs, re_)], columns=["s", "e", "tmpl_label", "is_tmpl"])
SQ["res_row"] = -1; SQ.loc[~SQ.is_tmpl, "res_row"] = np.arange((~SQ.is_tmpl).sum())
SQ = SQ.sort_values("s").reset_index(drop=True)
SQ["y"] = [ci[l] for l in np.where(SQ.is_tmpl, SQ.tmpl_label, ER.label.values[SQ.res_row.clip(0)])]
SQ["test"] = is_test[SQ.s.values]
SQ["gap"] = np.r_[1e9, tsec[SQ.s.values[1:]] - tsec[np.minimum(SQ.e.values[:-1], len(tsec) - 1)]]
NEAR = 15 * 60

def learn_trans(mask):
    C = np.ones((K, K)); y = SQ.y.values
    m = mask[1:] & ~SQ.test.values[1:] & ~SQ.test.values[:-1]
    np.add.at(C, (y[:-1][m], y[1:][m]), 1); return C / C.sum(1, keepdims=True)
A_near, A_far = learn_trans(SQ.gap.values < NEAR), learn_trans(SQ.gap.values >= NEAR)
pi0 = np.bincount(SQ.y[~SQ.test], minlength=K) / (~SQ.test).sum()

fig, ax = plt.subplots(figsize=(5.2, 4))
im = ax.imshow(A_near, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
ax.set_xticks(range(K), CATS, rotation=45, ha="right"); ax.set_yticks(range(K), CATS)
for i in range(K):
    for j in range(K): ax.text(j, i, f"{A_near[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if A_near[i, j] > 0.5 else "#333333")
ax.set_xlabel("next event"); ax.set_ylabel("previous event"); ax.set_title("Learned transitions, events < 15 min apart", loc="left")
plt.tight_layout(); plt.show()
""")
code(r"""
probaB = clfB.predict_proba(ER[FEAT])[:, [list(clfB.classes_).index(c) for c in CATS]]

def event_viterbi(df):
    logE = np.log(np.array([np.eye(K)[ci[r.tmpl_label]] * 0.999 + 0.001 / K if r.is_tmpl else probaB[r.res_row]
                            for r in df.itertuples()]) + 1e-12)
    lAn, lAf = np.log(A_near), np.log(A_far)
    d = np.log(pi0) + logE[0]; bp = np.zeros((len(df), K), int)
    for t in range(1, len(df)):
        M = d[:, None] + (lAn if df.gap.values[t] < NEAR else lAf); bp[t] = M.argmax(0); d = M.max(0) + logE[t]
    p = np.zeros(len(df), int); p[-1] = d.argmax()
    for t in range(len(df) - 1, 0, -1): p[t - 1] = bp[t, p[t]]
    return p

TS = SQ[SQ.test].reset_index(drop=True)
path = event_viterbi(TS)
res_rows = TS.res_row.values[~TS.is_tmpl.values]
lab_D = ER.pred_B.values.copy(); lab_D[res_rows] = np.array(CATS)[path[~TS.is_tmpl.values]]
AD = fill_leftover(A_tmpl + alloc_events(resid, rs, re_, lab_D, len(a)))
results["D: B + event-sequence HMM"] = AD
print(f"test EA = {ea(AD[is_test], Yv[is_test])[0]:.3f}  (Method B: {ea(AB[is_test], Yv[is_test])[0]:.3f})")
print(classification_report(ER.label.values[res_rows], lab_D[res_rows], labels=CATS, digits=3, zero_division=0))
""")
md(r"""
**Reading the event-HMM result.** The sequence model matches Method B, it does not beat it. That is informative:
B's classifier already gets the sequence context as *features* (gap to and size of the neighbouring events, time
since the last flush). The first-order transitions mostly repeat what the classifier already knows. The HMM
mainly trades bidet recall for precision. An HMM layer pays off most on top of a classifier that does **not** see
context, or when transitions carry more structure (e.g. an explicit-duration / semi-Markov model, or a "session"
state per bathroom visit).
""")

md("## 10. Results on the held-out year (2020)")
code(r"""
rows = {}
true_tot = Yv[is_test].sum(0)
for name, A in results.items():
    tot, per = ea(A[is_test], Yv[is_test])
    rows[name] = {"EA overall": tot, **{f"EA {c}": per[c] for c in CATS},
                  "max |share error| (pp)": 100 * np.abs(A[is_test].sum(0) - true_tot).max() / true_tot.sum()}
summary = pd.DataFrame(rows).T
summary.style.format("{:.3f}").format("{:.1f}", subset=["max |share error| (pp)"]).background_gradient(subset=["EA overall"], cmap="Blues")
""")
code(r"""
# Total volume per category over the test year: truth vs each method
best = "B: templates + classifier"
vol = pd.DataFrame({"truth": true_tot / 1000, **{n: A[is_test].sum(0) / 1000 for n, A in results.items()}}, index=CATS)
fig, ax = plt.subplots(figsize=(11, 3.4))
xs = np.arange(len(CATS)); w = 0.84 / len(vol.columns)
shades = {"truth": "#191919", "Baseline: hour-of-day prior": "#bbbbbb", "A: event classifier": "#a9cbf5",
          "B: templates + classifier": "#257de0", "C: factorial HMM": "#f6a77f", "D: B + event-sequence HMM": "#c4501a"}
for i, col in enumerate(vol.columns):
    ax.bar(xs + (i - (len(vol.columns) - 1) / 2) * w, vol[col], width=w - 0.02, color=shades[col], label=col)
ax.set_xticks(xs, CATS); ax.set_ylabel("litres (Jul–Nov 2020)"); ax.set_title("Volume per end use: truth vs estimate", loc="left")
ax.legend(ncol=3, loc="upper right", fontsize=8); plt.tight_layout(); plt.show()
(vol.assign(**{f"{n} error %": 100 * (vol[n] - vol.truth) / vol.truth for n in results})).round(1)
""")
code(r"""
# Same day as before, zoomed on a busy morning: truth vs Method B
win = slice(f"{day} 09:30", f"{day} 13:15")
fig, axs = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, sharey=True)
stack_plot(axs[0], Y.loc[win], f"Truth, {day} 09:30–13:15")
stack_plot(axs[1], pd.DataFrame(AB, index=Y.index, columns=CATS).loc[win], "Method B estimate, from the aggregate only")
axs[1].legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.15)); plt.tight_layout(); plt.show()
""")
code(r"""
# Daily composition across the test period: truth vs Method B (stacked daily litres)
def daily(A): return pd.DataFrame(A, index=Y.index, columns=CATS)[is_test].resample("D").sum().loc[lambda d: d.sum(axis=1) > 0] / 1000
dt_, db_ = daily(Yv), daily(AB)
fig, axs = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True, sharey=True)
for ax, d, ttl in [(axs[0], dt_, "Truth"), (axs[1], db_, "Method B")]:
    bottom = np.zeros(len(d))
    for c in CATS:
        ax.bar(d.index, d[c], bottom=bottom, color=COL[c], width=0.85, label=c, edgecolor="white", linewidth=0.3); bottom += d[c].values
    ax.set_ylabel("L/day"); ax.set_title(ttl, loc="left")
axs[1].legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.12)); plt.tight_layout(); plt.show()
print("daily-volume EA per category (Method B):", {c: round(1 - np.abs(db_[c]-dt_[c]).sum()/(2*dt_[c].sum()), 3) for c in CATS})
""")
code(r"""
# Where does Method B still confuse volume? Row-normalised confusion by litres on the test year.
def volume_confusion(A, truth):
    M = np.zeros((len(CATS), len(CATS)))
    act = truth.sum(1) > 0
    T, P = truth[act], A[act]
    tf = T / T.sum(1, keepdims=True)
    M = tf.T @ P                                                   # litres of true i assigned to j (proportional within bin)
    return pd.DataFrame(M / M.sum(1, keepdims=True), index=[f"true {c}" for c in CATS], columns=[f"est {c}" for c in CATS])
volume_confusion(AB[is_test], Yv[is_test]).style.format("{:.2f}").background_gradient(cmap="Blues", axis=None)
""")

md(r"""
## 11. Use it: decompose any 10-second aggregate series
`decompose()` takes an aggregate series (mL per 10 s, `DatetimeIndex`) and returns the per-category estimate using
the trained Method B. Below it is run on the 2020 aggregate and summarised by month.
""")
code(r"""
def decompose(q: pd.Series) -> pd.DataFrame:
    global tsec, hours, dow
    x = q.values.astype(float)
    saved = tsec, hours, dow                                     # feature helpers read these time arrays
    tsec, hours, dow = to_sec(q.index), (q.index.hour + q.index.minute / 60).values, q.index.day_of_week.values
    try:
        r, A, f = subtract_templates(x)
        s, e = segment(r)
        if len(s):
            F = context_features(event_features(r, s, e), s, e, toilet_starts=tsec[f["toilet"]])
            A += alloc_events(r, s, e, clfB.predict(F[FEAT]), len(x))
        A += np.clip(x - A.sum(1), 0, None)[:, None] * Hshare[q.index.hour]
    finally:
        tsec, hours, dow = saved
    return pd.DataFrame(A, index=q.index, columns=CATS)

est = decompose(Q[is_test])
monthly = pd.concat({"estimated L": est.resample("MS").sum() / 1000, "true L": Y[is_test].resample("MS").sum() / 1000}, axis=1)
monthly = monthly[monthly.index < "2020-11-01"]                    # Nov 2020 has only 3 days
monthly.index = monthly.index.strftime("%Y-%m"); monthly.round(0)
""")
code(r"""
share = pd.DataFrame({"estimated %": 100 * est.sum() / est.values.sum(), "true %": 100 * Y[is_test].sum() / Y[is_test].values.sum()})
share["error (pp)"] = share["estimated %"] - share["true %"]
share.round(1)
""")

md(r"""
## 12. Conclusions, limitations, next steps
**What works.**
* Fixtures with distinctive signatures are recovered well from the aggregate alone: **shower, toilet, laundry**.
* **Template subtraction** fixes the main failure of classifying one label per event: a toilet refill overlapping
  a tap. It lifts toilet accuracy and frees the overlapping tap volume for the classifier.
* Year-level **category shares** are estimated to within a few percentage points, on a year the model never saw.
* **Hidden Markov models.** The factorial HMM (C) is a principled generative decomposition that handles overlaps
  natively. It does well on fixtures with distinctive flow levels, but it cannot split taps that share the same
  level. The event-sequence HMM (D) gives results equivalent to B, because B already has the sequence context as features.

**What is hard.** Kitchen faucet, washbasin and bidet are physically similar taps (similar flow, short duration).
They are separated mainly by time of day and context, so per-event accuracy among them is moderate. This matches
the literature, where "faucet" is usually one merged class.

**Limitations to keep in mind.**
* **One household, one occupant.** The models learn *this* home's habits. Another home needs its own labelled
  data or a transfer/adaptation step (e.g. a few days of diary labels, or unsupervised clustering + label matching).
* Toilet and dishwasher are logged in WEUSEDTO as nominal constant-flow rectangles. Real cistern refills taper,
  so a real-meter template detector needs tolerance for shape (e.g. DTW or a learned matched filter).
* The aggregate is the sum of real fixture sensors, because the dataset's whole-house feed is corrupted (Section
  3.1). A real meter adds quantisation (e.g. 0.1 L pulses) and noise. A robustness check would quantise $Q(t)$
  before running the pipeline.

**Next steps.** (1) Validate on the Illinois (Stillwell lab) labelled home to test transfer. (2) Replace the
event classifier with a sequence model (seq2point CNN / bi-LSTM) trained on the residual. (3) Strengthen the HMMs: an
explicit-duration (hidden semi-Markov) FHMM would model the fixed 360 s toilet refill and shower lengths directly.
Time-of-day-dependent transition matrices would give the FHMM the timing cue it currently lacks.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "water_disaggregation.ipynb")
print("wrote water_disaggregation.ipynb with", len(cells), "cells")
