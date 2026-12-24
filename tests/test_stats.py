import numpy as np
import pytest

from hotpath.measure.stats import speedup


def test_known_speedup_is_recovered() -> None:
    noise = np.random.default_rng(0).lognormal(0, 0.05, size=(2, 200))
    result = speedup(2.0 * noise[0], noise[1])
    assert result.speedup == pytest.approx(2.0, rel=0.03)
    assert result.low < 2.0 < result.high
    assert result.verdict == "faster"


def test_swapping_sides_inverts_the_ratio() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.uniform(1, 2, 50), rng.uniform(3, 4, 50)
    assert speedup(a, b).speedup == pytest.approx(1 / speedup(b, a).speedup)
    assert speedup(a, b).verdict == "slower"


def test_false_alarm_rate_is_near_the_stated_level() -> None:
    rng = np.random.default_rng(2)
    trials = 400
    alarms = 0
    for _ in range(trials):
        drift = np.linspace(1, 1.5, 30)  # both contenders slow down together
        a, b = drift * rng.lognormal(0, 0.05, size=(2, 30))
        alarms += speedup(a, b, resamples=500).verdict != "no clear difference"
    assert alarms / trials < 0.09


@pytest.mark.parametrize(
    ("baseline", "contender"),
    [
        ([1.0] * 9, [1.0] * 9),
        ([1.0] * 10, [1.0] * 11),
        ([0.0] * 10, [1.0] * 10),
        ([float("nan")] * 10, [1.0] * 10),
    ],
)
def test_bad_input_is_refused(baseline: list[float], contender: list[float]) -> None:
    with pytest.raises(ValueError):
        speedup(baseline, contender)
