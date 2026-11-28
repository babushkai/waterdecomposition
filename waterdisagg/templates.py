"""Find and remove fixtures that always draw the same flow for the same time (toilet refill, dishwasher)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Template:
    name: str
    category: str
    level: float      # mL per bin while running
    n_bins: int       # how long it runs

    @classmethod
    def from_log(cls, name: str, category: str, log: pd.DataFrame, bin_seconds: int = 10) -> "Template":
        duration_s = (log.end - log.start).dt.total_seconds().median()
        return cls(name, category, level=log.flow.median() * bin_seconds, n_bins=round(duration_s / bin_seconds))

    def describe(self) -> str:
        return f"{self.name}: {self.level * 6 / 1000:.2f} L/min for {self.n_bins * 10} s"


def find(flow: pd.Series, template: Template, tolerance: float = 0.05, min_on_level: float = 0.5) -> np.ndarray:
    """Positions where the template starts.

    A window qualifies when the flow never drops below the template level, and at least half of
    its bins sit on that level (the rest may have other fixtures running on top). Windows that overlap
    an earlier match are skipped.
    """
    window = template.n_bins - 1          # an unaligned start leaves a partial bin at each edge
    never_below = flow.rolling(window).min() >= template.level * (1 - tolerance)
    on_level = (flow - template.level).abs() <= template.level * tolerance
    mostly_on_level = on_level.rolling(window).mean() >= min_on_level

    starts, next_free = [], 0
    for end in np.flatnonzero((never_below & mostly_on_level).to_numpy()):
        start = end - window + 1
        if start >= next_free:
            starts.append(start)
            next_free = end + 2
    return np.array(starts, dtype=int)


def subtract(flow: pd.Series, templates: list[Template], categories: list[str]):
    """Remove every detected template from the flow.

    Returns (residual flow, volume attributed to templates per category, detected start times per template).
    """
    residual = flow.to_numpy(dtype=float).copy()
    attributed = np.zeros((len(flow), len(categories)))
    detected = {}
    for t in templates:
        k = categories.index(t.category)
        starts = find(pd.Series(residual, index=flow.index), t)
        for s in starts:
            body = slice(s, s + t.n_bins - 1)
            take = np.minimum(residual[body], t.level)
            residual[body] -= take
            attributed[body, k] += take
            for edge in (s - 1, s + t.n_bins - 1):        # the leftover bin's worth, split across the edges
                if 0 <= edge < len(residual):
                    part = min(residual[edge], t.level / 2)
                    residual[edge] -= part
                    attributed[edge, k] += part
        detected[t.name] = flow.index[starts]
    return (pd.Series(residual, index=flow.index, name="residual"),
            pd.DataFrame(attributed, index=flow.index, columns=categories),
            detected)
