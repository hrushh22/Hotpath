"""Interleaved timing of several functions on CPU or GPU."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np


class Clock(Protocol):
    def time(self, fn: Callable[[], Any], calls: int) -> float:
        """Seconds for `calls` calls of `fn`, including all the work they start."""
        ...


class CpuClock:
    def time(self, fn: Callable[[], Any], calls: int) -> float:
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        return time.perf_counter() - start


class CudaClock:
    """Wall time between two synchronisation points, so queued GPU work is counted and earlier work is not."""

    def __init__(self) -> None:
        import torch

        self._sync = torch.cuda.synchronize

    def time(self, fn: Callable[[], Any], calls: int) -> float:
        self._sync()
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        self._sync()
        return time.perf_counter() - start


def _calls_for(fn: Callable[[], Any], clock: Clock, min_seconds: float, max_calls: int) -> int:
    """Double the number of calls until one sample is long enough for the clock to resolve."""
    calls = 1
    while calls < max_calls and clock.time(fn, calls) < min_seconds:
        calls *= 2
    return min(calls, max_calls)


def measure(
    contenders: Mapping[str, Callable[[], Any]],
    clock: Clock,
    *,
    rounds: int = 30,
    warmup: int = 3,
    min_seconds: float = 0.005,
    max_calls: int = 1 << 16,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Seconds per call of each contender, one value per round, with a new random order every round."""
    if not contenders:
        raise ValueError("nothing to measure")
    if rounds < 1 or warmup < 0:
        raise ValueError("rounds must be positive and warmup not negative")
    calls = {}
    for name, fn in contenders.items():
        clock.time(fn, 1)  # the first call can include compilation, so it must not set the sample length
        calls[name] = _calls_for(fn, clock, min_seconds, max_calls)
        for _ in range(warmup):
            clock.time(fn, calls[name])
    names = list(contenders)
    rng = np.random.default_rng(seed)
    times: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(rounds):
        for i in rng.permutation(len(names)):
            name = names[i]
            times[name].append(clock.time(contenders[name], calls[name]) / calls[name])
    return times
