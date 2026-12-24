from collections.abc import Callable
from typing import Any

import pytest

from hotpath.measure.timing import CpuClock, measure


class FakeClock:
    """Each function returns its own cost, so the expected times are exact."""

    def __init__(self) -> None:
        self.samples: list[tuple[float, int]] = []

    def time(self, fn: Callable[[], Any], calls: int) -> float:
        cost = float(fn())
        self.samples.append((cost, calls))
        return cost * calls


def test_times_are_per_call_and_samples_are_long_enough() -> None:
    clock = FakeClock()
    times = measure({"fast": lambda: 0.001, "slow": lambda: 1.0}, clock, rounds=12, min_seconds=0.005)
    assert times["fast"] == pytest.approx([0.001] * 12)
    assert times["slow"] == pytest.approx([1.0] * 12)
    assert all(cost * calls >= 0.005 for cost, calls in clock.samples[-24:])


def test_every_round_runs_each_contender_once_in_changing_order() -> None:
    clock = FakeClock()
    measure({"a": lambda: 1.0, "b": lambda: 2.0, "c": lambda: 3.0}, clock, rounds=20)
    order = [cost for cost, _ in clock.samples[-60:]]
    rounds = [tuple(order[i : i + 3]) for i in range(0, 60, 3)]
    assert all(sorted(r) == [1.0, 2.0, 3.0] for r in rounds)
    assert len(set(rounds)) > 1


def test_call_limit_stops_an_unmeasurably_fast_function() -> None:
    clock = FakeClock()
    measure({"zero": lambda: 0.0}, clock, rounds=1, max_calls=8)
    assert max(calls for _, calls in clock.samples) == 8


def test_cpu_clock_counts_calls() -> None:
    seen: list[int] = []
    assert CpuClock().time(lambda: seen.append(1), 5) > 0
    assert len(seen) == 5


def test_nothing_to_measure_is_an_error() -> None:
    with pytest.raises(ValueError):
        measure({}, CpuClock())
