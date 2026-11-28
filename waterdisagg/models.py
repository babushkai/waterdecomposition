"""Disaggregation models: hour-of-day baseline, event classifier, factorial HMM, event-sequence HMM."""
from __future__ import annotations

import itertools
from functools import reduce

import numpy as np
import pandas as pd
from hmmlearn.base import BaseHMM
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier


# --------------------------------------------------------------------------------------------- baseline
class HourOfDayPrior:
    """Split each bin's volume by the average category mix for that hour of the day."""

    def fit(self, truth: pd.DataFrame) -> "HourOfDayPrior":
        by_hour = truth.groupby(truth.index.hour).sum().reindex(range(24), fill_value=0)
        self.shares_ = by_hour.div(by_hour.sum(axis=1), axis=0).fillna(1 / truth.shape[1])
        return self

    def predict(self, flow: pd.Series) -> pd.DataFrame:
        return self.shares_.loc[flow.index.hour].set_axis(flow.index).mul(flow, axis=0)

    def fill_unassigned(self, allocation: pd.DataFrame, flow: pd.Series) -> pd.DataFrame:
        """Spread any volume a method left unassigned (e.g. tiny sub-threshold flows) by the hourly mix."""
        leftover = (flow - allocation.sum(axis=1)).clip(lower=0)
        return allocation + self.predict(leftover)


# ------------------------------------------------------------------------------------- event classifier
def event_classifier() -> HistGradientBoostingClassifier:
    """Gradient-boosted trees. Balanced class weights stop the rare bidet class from being ignored."""
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)


# ---------------------------------------------------------------------------------------- factorial HMM
class FactorialHMM:
    """One hidden Markov chain per category; the meter observes the sum of their flows.

    Each chain is learned from sub-metered training data. Its "on" levels come from k-means on the
    category's flow, and its transition matrix from counting state changes. The chains are then combined
    into one joint `hmmlearn.GaussianHMM` (one state per combination of chain states) and decoded with Viterbi.
    """

    def __init__(self, n_on_states: dict[str, int], noise_ml: float = 15.0, off_below_ml: float = 5.0):
        self.n_on_states = n_on_states
        self.noise_ml = noise_ml
        self.off_below_ml = off_below_ml

    def fit(self, truth: pd.DataFrame) -> "FactorialHMM":
        self.categories_ = list(self.n_on_states)
        self.chains_ = {c: self._fit_chain(truth[c].to_numpy(), n) for c, n in self.n_on_states.items()}
        self.hmm_ = self._combine_chains()
        return self

    def _fit_chain(self, x: np.ndarray, n_on: int) -> dict:
        on = x > self.off_below_ml
        levels = np.sort(KMeans(n_on, n_init=10, random_state=0).fit(x[on, None]).cluster_centers_.ravel())
        state = np.where(on, 1 + np.abs(x[:, None] - levels).argmin(axis=1), 0)
        counts = pd.crosstab(state[:-1], state[1:]).to_numpy() + 1          # +1: Laplace smoothing
        return {
            "means": np.r_[0.0, levels],
            "stds": np.array([1.0] + [x[state == k].std() for k in range(1, n_on + 1)]),
            "transmat": counts / counts.sum(axis=1, keepdims=True),
        }

    def _combine_chains(self) -> GaussianHMM:
        chains = list(self.chains_.values())
        self.joint_states_ = np.array(list(itertools.product(*[range(len(c["means"])) for c in chains])))
        means = sum(c["means"][self.joint_states_[:, k]] for k, c in enumerate(chains))
        variances = sum(c["stds"][self.joint_states_[:, k]] ** 2 for k, c in enumerate(chains)) + self.noise_ml ** 2

        hmm = GaussianHMM(n_components=len(self.joint_states_), covariance_type="diag", init_params="", params="")
        hmm.transmat_ = reduce(np.kron, [c["transmat"] for c in chains])     # chains switch independently
        hmm.startprob_ = reduce(np.kron, [c["transmat"][0] for c in chains])  # first bin after an idle period
        hmm.means_ = means[:, None]
        hmm.covars_ = variances[:, None]
        return hmm

    def predict(self, flow: pd.Series, event_id: pd.Series) -> pd.DataFrame:
        """Decode every event independently (the house is idle in between)."""
        active = event_id.notna()
        x = flow[active]
        lengths = x.groupby(event_id[active]).size().to_numpy()
        _, joint = self.hmm_.decode(x.to_numpy()[:, None], lengths=lengths)

        chain_means = np.column_stack([
            c["means"][self.joint_states_[joint, k]] for k, c in enumerate(self.chains_.values())
        ])
        total = chain_means.sum(axis=1, keepdims=True)
        shares = np.divide(chain_means, total, out=np.zeros_like(chain_means), where=total > 0)

        out = pd.DataFrame(0.0, index=flow.index, columns=self.categories_)
        out.loc[active] = shares * x.to_numpy()[:, None]     # rescale so the parts add up to the meter
        return out


# ---------------------------------------------------------------------------------- event-sequence HMM
class EventSequenceHMM(BaseHMM):
    """HMM over the sequence of usage events. Hidden state = category of each event.

    Transitions are learned from labelled event sequences within "sessions" (events less than
    `session_gap` apart). Emissions are not modelled here: `decode` takes per-event log-scores, e.g.
    log-probabilities from a classifier trained with balanced class weights (proportional to log P(event | category)).
    """

    def __init__(self, categories: list[str], session_gap: str = "15min"):
        super().__init__(n_components=len(categories))
        self.categories = categories
        self.session_gap = session_gap

    def sessions(self, events: pd.DataFrame) -> pd.Series:
        new_session = (events.start - events.end.shift()) > pd.Timedelta(self.session_gap)
        return new_session.cumsum()

    def fit_transitions(self, events: pd.DataFrame, labels: pd.Series) -> "EventSequenceHMM":
        session = self.sessions(events)
        previous = labels.groupby(session).shift()
        counts = pd.crosstab(previous, labels).reindex(index=self.categories, columns=self.categories, fill_value=0) + 1
        first = labels[previous.isna()].value_counts().reindex(self.categories, fill_value=0) + 1
        self.transmat_ = (counts.T / counts.sum(axis=1)).T.to_numpy()
        self.startprob_ = (first / first.sum()).to_numpy()
        return self

    def decode_events(self, events: pd.DataFrame, log_scores: np.ndarray) -> pd.Series:
        lengths = self.sessions(events).value_counts(sort=False).sort_index().to_numpy()
        _, path = self.decode(log_scores, lengths=lengths)
        return pd.Series(np.array(self.categories)[path], index=events.index)

    # hmmlearn hooks: emissions are given directly as scores
    def _compute_log_likelihood(self, X):
        return X

    def _check(self):
        self.startprob_ = np.asarray(self.startprob_)
        self.transmat_ = np.asarray(self.transmat_)

    def _init(self, X, lengths=None):
        pass

    def _get_n_fit_scalars_per_param(self):
        return {}
