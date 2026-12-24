"""Statistics for comparing two sets of run times.

Times are paired by round: in each round every contender runs once, in random order. Resampling whole rounds keeps
slow drift (heat, a busy neighbour) from looking like a difference between contenders.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_ROUNDS = 10


@dataclass(frozen=True)
class Ratio:
    """Speedup of a contender over the baseline: above 1 means the contender is faster."""

    speedup: float
    low: float
    high: float
    rounds: int

    @property
    def verdict(self) -> str:
        if self.low > 1:
            return "faster"
        if self.high < 1:
            return "slower"
        return "no clear difference"


def _times(values: ArrayLike) -> NDArray[np.float64]:
    times = np.asarray(values, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("expected one time per round")
    if not np.all(np.isfinite(times)) or np.any(times <= 0):
        raise ValueError("times must be positive and finite")
    return times


def speedup(
    baseline: ArrayLike, contender: ArrayLike, *, level: float = 0.95, resamples: int = 5000, seed: int = 0
) -> Ratio:
    """Median baseline time over median contender time, with a percentile bootstrap interval over rounds."""
    base, cont = _times(baseline), _times(contender)
    if len(base) != len(cont):
        raise ValueError("baseline and contender need the same rounds")
    if len(base) < MIN_ROUNDS:
        raise ValueError(f"need at least {MIN_ROUNDS} rounds, got {len(base)}")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    picks = np.random.default_rng(seed).integers(0, len(base), size=(resamples, len(base)))
    draws = np.median(base[picks], axis=1) / np.median(cont[picks], axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return Ratio(float(np.median(base) / np.median(cont)), float(low), float(high), len(base))
