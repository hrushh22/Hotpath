import pytest

from hotpath.kernels.bottleneck import gpu_work, median_columns


def test_gpu_work_is_per_token_and_leaves_out_copies() -> None:
    events = [("multiply", 3000.0), ("multiply", 1000.0), ("fmha_16", 500.0), ("Memcpy DtoH", 9000.0)]
    work = gpu_work(events, tokens=2, top=1)
    assert work["gpu_ms_per_token"] == pytest.approx(2.25)
    assert work["attention_ms_per_token"] == pytest.approx(0.25)
    assert work["launches_per_token"] == 1.5
    assert work["largest"] == {"multiply": {"ms_per_token": 2.0, "launches_per_token": 1.0}}


def test_clock_samples_ignore_a_line_that_was_cut_off() -> None:
    assert median_columns("1590, 60.5\n1000, 50.5\n1200, 55.5\n12") == [1200.0, 55.5]
