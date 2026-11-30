"""Neural source separation: a convolutional network that splits the meter flow into categories bin by bin.

Unlike the event classifier, it does not give an event one label: at every 10 s bin it predicts the share of the
flow that belongs to each category, so overlapping uses are split naturally. Its output is a softmax over
categories multiplied by the input flow, so the parts always add up to the meter reading.

Training uses *synthetic mixing*: because every fixture is sub-metered, real usage from another time can be laid
on top of a training window, and the truth of the new mixture is simply the sum of the two truths. This gives the
model many more overlaps to learn from than the house produced on its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn


# ------------------------------------------------------------------------------------------------- inputs
def make_inputs(flow: pd.Series, template_volume: pd.DataFrame | None = None) -> pd.DataFrame:
    """Input channels per bin: flow (L per 10 s), time of day, weekday flag, and where templates were found."""
    hour = flow.index.hour + flow.index.minute / 60
    channels = {
        "flow": flow / 1000,
        "log_flow": np.log1p(flow / 10),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "weekend": (flow.index.day_of_week >= 5).astype(float),
    }
    if template_volume is not None:
        for c in template_volume.columns[template_volume.sum() > 0]:
            channels[f"template_{c}"] = (template_volume[c] > 0).astype(float)
    return pd.DataFrame(channels, index=flow.index)


def split_days(frame: pd.DataFrame) -> list[np.ndarray]:
    """One array per day, shape (n_bins, n_columns). Days are the natural break: the grid skips invalid days."""
    return [g.to_numpy(dtype=np.float32) for _, g in frame.groupby(frame.index.normalize())]


# -------------------------------------------------------------------------------------------------- model
class SeparationNet(nn.Module):
    """Stack of dilated 1-D convolutions (non-causal), so each bin sees about ±43 minutes of context."""

    def __init__(self, n_inputs: int, n_categories: int, width: int = 64, dilations=(1, 2, 4, 8, 16, 32, 64, 128)):
        super().__init__()
        self.inp = nn.Conv1d(n_inputs, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU(), nn.Conv1d(width, width, 1))
            for d in dilations
        )
        self.norms = nn.ModuleList(nn.GroupNorm(8, width) for _ in dilations)
        self.out = nn.Conv1d(width, n_categories, 1)

    def forward(self, x):                       # x: (batch, channels, time)
        h = self.inp(x)
        for block, norm in zip(self.blocks, self.norms):
            h = h + block(norm(h))
        return self.out(h).softmax(dim=1)       # shares per category, sum to 1 at every bin


def volume_weighted_cross_entropy(shares, target):
    """Cross-entropy between predicted and true shares, weighted by volume: a litre counts the same wherever it is.

    Used for training. EA itself (an L1 loss) gives vanishing gradients once the softmax saturates.
    """
    return -(target * shares.clamp(min=1e-6).log()).sum() / target.sum().clamp(min=1e-6)


# ------------------------------------------------------------------------------------------------ training
@dataclass
class TrainConfig:
    window: int = 512             # bins per training crop (~85 min)
    batch_size: int = 32
    steps_per_epoch: int = 200
    max_epochs: int = 40
    patience: int = 6             # early stopping on the validation days
    lr: float = 1e-3
    mix_prob: float = 0.5         # chance of overlaying usage from another time on a crop
    seed: int = 0


class NeuralDisaggregator:
    def __init__(self, categories: list[str], config: TrainConfig | None = None, device: str | None = None):
        self.categories = categories
        self.config = config or TrainConfig()
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

    # --------------------------------------------------------------------- batches
    def _crop(self, rng, days, active_days):
        w = self.config.window
        day = days[active_days[rng.integers(len(active_days))]]
        start = rng.integers(0, len(day) - w + 1)
        return day[start:start + w].copy()

    def _batch(self, rng, days, active_days, mix: bool):
        """Each crop: input channels then truth columns. Mixing adds another crop's flow and truth (not its time)."""
        n_in = self.n_inputs_
        crops = []
        for _ in range(self.config.batch_size):
            crop = self._crop(rng, days, active_days)
            if mix and rng.random() < self.config.mix_prob:
                other = self._crop(rng, days, active_days)
                length = rng.integers(30, 180)                      # 5 to 30 minutes of someone else's usage
                keep = np.zeros(len(other), bool)
                s = rng.integers(0, len(other) - length)
                keep[s:s + length] = True
                extra_truth = other[:, n_in:] * keep[:, None]
                extra = extra_truth.sum(axis=1)
                crop[:, n_in:] += extra_truth
                crop[:, 0] += extra / 1000
                crop[:, 1] = np.log1p(crop[:, 0] * 100)
            crops.append(crop)
        b = torch.from_numpy(np.stack(crops)).permute(0, 2, 1).to(self.device)
        return b[:, :n_in], b[:, 0] * 1000, b[:, n_in:]                # inputs, flow in mL, truth in mL

    # --------------------------------------------------------------------- fit / predict
    def fit(self, inputs: pd.DataFrame, truth: pd.DataFrame, validation_days: int = 30, mix: bool = True, verbose=True):
        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.input_columns_ = list(inputs.columns)
        self.n_inputs_ = len(self.input_columns_)

        days = split_days(pd.concat([inputs, truth[self.categories]], axis=1))
        train_days, val_days = days[:-validation_days], days[-validation_days:]
        active = np.array([i for i, d in enumerate(train_days) if d[:, self.n_inputs_:].sum() > 0])

        self.net_ = SeparationNet(self.n_inputs_, len(self.categories)).to(self.device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=cfg.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.max_epochs)

        best, best_state, waited, self.history_ = np.inf, None, 0, []
        for epoch in range(cfg.max_epochs):
            self.net_.train()
            losses = []
            for _ in range(cfg.steps_per_epoch):
                x, flow, target = self._batch(rng, train_days, active, mix)
                loss = volume_weighted_cross_entropy(self.net_(x), target)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            sched.step()
            val = self._evaluate(val_days)
            self.history_.append({"epoch": epoch, "train_loss": np.mean(losses), "val_loss": val})
            if verbose:
                print(f"epoch {epoch:2d}  train cross-entropy {np.mean(losses):.3f}  validation EA {1 - val:.3f}")
            if val < best - 1e-4:
                best, waited = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                waited += 1
                if waited >= cfg.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.history_ = pd.DataFrame(self.history_).set_index("epoch")
        return self

    @torch.no_grad()
    def _shares(self, day_inputs: np.ndarray) -> np.ndarray:
        self.net_.eval()
        x = torch.from_numpy(np.ascontiguousarray(day_inputs, dtype=np.float32).copy()).T.unsqueeze(0).to(self.device)
        return self.net_(x)[0].T.cpu().numpy()

    @torch.no_grad()
    def _evaluate(self, days) -> float:
        err = total = 0.0
        for d in days:
            shares = self._shares(d[:, :self.n_inputs_])
            pred = shares * (d[:, 0:1] * 1000)
            target = d[:, self.n_inputs_:]
            err += np.abs(pred - target).sum(); total += target.sum()
        return err / (2 * total)

    def predict(self, inputs: pd.DataFrame, flow: pd.Series) -> pd.DataFrame:
        """Volume per category per bin: predicted shares times the flow being split."""
        parts = []
        for _, day in inputs[self.input_columns_].groupby(inputs.index.normalize()):
            parts.append(pd.DataFrame(self._shares(day.to_numpy(np.float32)), index=day.index, columns=self.categories))
        return pd.concat(parts).mul(flow, axis=0)
