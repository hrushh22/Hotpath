import hashlib
from pathlib import Path
from typing import Any

import pytest

from hotpath.serving import models, report
from hotpath.serving.workload import Workload


def make_round(wall: float, failed: int = 0) -> dict[str, Any]:
    good = {"ok": True, "error": None, "ttft_s": 0.1, "tpot_s": 0.02, "latency_s": 1.0, "output_tokens": 100}
    good["cached_tokens"] = 0
    bad = {**good, "ok": False, "error": "disconnected mid-stream", "latency_s": 99.0}
    return {"wall_s": wall, "requests": [good, good, *[bad] * failed]}


def make_report(server: str, weights: str, rounds: int = 10, **extra: Any) -> dict[str, Any]:
    return {
        "server": {"name": server, "format": weights},
        "manifest": {"gpus": [{"name": "Tesla T4"}]},
        "workload": {"prompt_tokens": 512, "output_tokens": 128, "seed": 0, **extra},
        "complete": True,
        "levels": {"16": [make_round(2.0, failed=1)] * rounds, "4": [make_round(4.0)] * rounds},
    }


def test_summary_counts_failures_and_keeps_them_out_of_the_latencies() -> None:
    table = report.summary([make_report("llama.cpp", "fp16"), make_report("vllm", "q4")])
    rows = [line for line in table.splitlines() if line.startswith("| llama.cpp")]
    assert [row.split("|")[3].strip() for row in rows] == ["4", "16"]  # ordered as numbers, not as text
    assert "10/30" in rows[1] and "100 [100, 100]" in rows[1]  # 200 tokens in 2 s
    assert "99.0" not in table
    assert "10 failed with `disconnected mid-stream`" in table
    assert "4-bit (bitsandbytes)" in table and "mixes the server and the format" in table


def test_few_rounds_give_no_interval() -> None:
    row = report.summary([make_report("vllm", "fp16", rounds=3)]).splitlines()[2]
    assert "[" not in row


def test_different_workloads_are_not_put_in_one_table() -> None:
    other = make_report("vllm", "fp16")
    other["workload"]["seed"] = 1
    with pytest.raises(ValueError, match="different workloads"):
        report.summary([make_report("llama.cpp", "fp16"), other])


def test_bootstrap_interval_covers_the_spread_of_rounds() -> None:
    rounds = [make_round(wall) for wall in (1.0, 2.0) * 10]
    value, low, high = report.bootstrap(rounds, report.throughput)
    assert low is not None and high is not None
    assert low <= value <= high and low < high


def test_workload_is_seeded_and_never_repeats_a_prompt() -> None:
    workload = Workload(prompt_tokens=16, rounds=2)
    prompts = [p for level in workload.levels for r in (-1, 0, 1) for p in workload.prompts(level, r)]
    assert len({tuple(p) for p in prompts}) == len(prompts)
    assert all(len(p) == 16 for p in prompts)
    assert workload.prompts(4, 0) == Workload(prompt_tokens=16, rounds=2).prompts(4, 0)
    assert workload.prompts(4, 0) != Workload(prompt_tokens=16, seed=1).prompts(4, 0)


@pytest.mark.parametrize("change", [{"levels": (1, 4)}, {"requests": (1, 2, 16)}, {"rounds": 0}])
def test_workload_rejects_bad_settings(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Workload(**change)


def test_fetch_checks_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = tmp_path / "hub"
    source = hub / "Org/Model/resolve/abc"
    source.mkdir(parents=True)
    (source / "small").write_bytes(b"hello\n")
    (source / "big").write_bytes(b"weights")
    files = {"small": "ce013625030ba8dba906f756967f9e9ca394464a", "big": hashlib.sha256(b"weights").hexdigest()}
    monkeypatch.setitem(models.REPOS, "base", models.Repo("Org/Model", "abc", files))
    folder = models.fetch("base", tmp_path / "out", hub=hub.as_uri())
    assert (folder / "big").read_bytes() == b"weights"
    (source / "big").write_bytes(b"tampered")
    (folder / "big").unlink()
    with pytest.raises(RuntimeError, match="pinned hash"):
        models.fetch("base", tmp_path / "out", hub=hub.as_uri())
    assert not (folder / "big").exists()


def test_throughput_ratio_finds_a_known_difference() -> None:
    slow = [make_round(2.0 + 0.01 * (i % 3)) for i in range(12)]
    fast = [make_round(1.0 + 0.01 * (i % 2)) for i in range(10)]
    ratio = report.throughput_ratio(fast, slow)
    assert ratio.low <= ratio.speedup <= ratio.high
    assert ratio.speedup == pytest.approx(2.0, rel=0.02)
    with pytest.raises(ValueError, match="at least"):
        report.throughput_ratio(fast[:3], slow)
