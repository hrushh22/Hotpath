import numpy as np
import pytest

from hotpath.kernels.bench import summarise, verdict
from hotpath.measure.stats import Ratio


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        ([(1.05, 1.2), (1.03, 1.1), (1.04, 1.3)], "faster"),
        ([(1.05, 1.2), (1.01, 1.1), (1.04, 1.3)], "no clear difference"),  # one repeat is inside the margin
        ([(0.8, 0.9), (0.7, 0.97), (0.9, 0.95)], "slower"),
        ([(0.8, 0.9), (1.1, 1.2), (0.9, 0.95)], "no clear difference"),
        ([], "no clear difference"),
    ],
)
def test_verdict_follows_the_preregistered_rule(intervals: list[tuple[float, float]], expected: str) -> None:
    assert verdict([Ratio((low + high) / 2, low, high, 30) for low, high in intervals]) == expected


def test_summary_compares_with_both_baselines() -> None:
    rng = np.random.default_rng(0)
    repeats = [
        {name: list(cost * rng.lognormal(0, 0.01, 30)) for name, cost in (("eager", 3), ("compile", 1), ("hotpath", 1))}
        for _ in range(3)
    ]
    out = summarise(repeats, ("eager", "compile"))
    assert out["vs_eager"]["verdict"] == "faster"
    assert out["vs_compile"]["verdict"] == "no clear difference"
    assert out["vs_eager"]["repeats"][0]["speedup"] == pytest.approx(3, rel=0.03)
