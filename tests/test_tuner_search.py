"""Searches run against a simulated benchmark whose true speeds are known. All numbers are synthetic."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from hotpath import cli
from hotpath.tuner import search
from hotpath.tuner.bench import BenchError, Config, Sample, Session

BASELINE = Config("portable", "m")


class Simulated:
    """True seconds per configuration, plus noise and a slow drift shared by everything."""

    def __init__(self, truth: dict[Config, float], noise: float = 0.03, seed: int = 1) -> None:
        self.truth, self.noise = truth, noise
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def __call__(self, config: Config) -> Sample:
        self.calls += 1
        t = self.truth[config] * float(self.rng.lognormal(0, self.noise)) * (1 + self.calls * 1e-4)
        return Sample(t / 2, t / 2, t)


def space(count: int = 36) -> dict[Config, float]:
    truth = {BASELINE: 4.0}
    for i in range(count - 1):
        truth[Config(f"v{i}", "m")] = 1.0 + 0.08 * i
    return truth


@pytest.mark.parametrize("seed", range(10))
def test_halving_finds_the_best_or_a_near_tie_and_costs_less(seed: int) -> None:
    truth = space()
    quick = search.halving(Session(Simulated(truth, seed=seed), seed), list(truth), search.Workload())
    assert truth[quick.ranked[0]] <= 1.08 * min(truth.values())
    assert quick.runs < 0.5 * 10 * len(truth)


def test_the_speedup_is_measured_on_fresh_rounds_and_is_close_to_the_truth() -> None:
    truth = space()
    session = Session(Simulated(truth))
    report = search.recommend(session, list(truth), BASELINE, search.Workload(), mode="both")
    assert report["winner"] == asdict(Config("v0", "m"))
    ratio = report["against_baseline"]
    assert ratio["speedup"] == pytest.approx(4.0, rel=0.05)
    assert ratio["low"] < ratio["speedup"] < ratio["high"] and ratio["rounds"] == 20
    phases = [r["phase"] for r in session.records]
    assert phases.index("confirm") > max(i for i, p in enumerate(phases) if p != "confirm")
    comparison = report["search_comparison"]
    assert comparison["same_pick"] and comparison["seconds_saved"] > 0
    assert comparison["halving"]["runs"] < comparison["full"]["runs"] == 360


def test_equal_configurations_are_reported_as_tied() -> None:
    truth = {Config("a", "m"): 1.0, Config("b", "m"): 1.0, Config("c", "m"): 2.0, BASELINE: 4.0}
    report = search.recommend(Session(Simulated(truth)), list(truth), BASELINE, search.Workload())
    winner = report["winner"]["variant"]
    assert winner in "ab"
    assert [c["variant"] for c in report["tied"]] == ["b" if winner == "a" else "a"]


def test_the_workload_mix_changes_the_winner() -> None:
    reader, writer = Config("reader", "m"), Config("writer", "m")

    def measure(config: Config) -> Sample:
        return Sample(1, 3, 4) if config == reader else Sample(3, 1, 4)

    for mix, expected in ((search.Workload(1000, 10), reader), (search.Workload(10, 1000), writer)):
        assert search.halving(Session(measure), [writer, reader], mix).ranked[0] == expected


class Flaky(Simulated):
    """Raises a given error for one variant, from a given call on."""

    def __init__(self, truth: dict[Config, float], variant: str, kind: str, after: int = 0) -> None:
        super().__init__(truth)
        self.variant, self.kind, self.after = variant, kind, after

    def __call__(self, config: Config) -> Sample:
        sample = super().__call__(config)
        if config.variant == self.variant and self.calls > self.after:
            raise BenchError(self.kind, "synthetic")
        return sample


@pytest.mark.parametrize("kind", ["crash", "out of memory", "bad output"])
def test_a_failing_best_configuration_is_dropped_and_listed(kind: str) -> None:
    truth = space(12)
    session = Session(Flaky(truth, "v0", kind))
    report = search.recommend(session, list(truth), BASELINE, search.Workload(), mode="both")
    assert report["winner"]["variant"] == "v1"
    assert session.failures() == [{"config": asdict(Config("v0", "m")), "reason": f"{kind}: synthetic"}]


def test_a_failing_baseline_or_winner_is_stated_not_hidden() -> None:
    truth = space(4)
    report = search.recommend(Session(Flaky(truth, "portable", "crash")), list(truth), BASELINE, search.Workload())
    assert report["against_baseline"] is None and report["problems"]

    truth = {Config("a", "m"): 1.0, BASELINE: 4.0}
    session = Session(Flaky(truth, "a", "crash", after=18))  # survives the search, fails during confirmation
    report = search.recommend(session, list(truth), BASELINE, search.Workload())
    assert report["winner"] is None and "during confirmation" in report["problems"][0]


def test_everything_failing_gives_no_winner() -> None:
    def measure(config: Config) -> Sample:
        raise BenchError("crash", "synthetic")

    report = search.recommend(Session(measure), [BASELINE], BASELINE, search.Workload(), mode="both")
    assert report["winner"] is None and report["problems"] == ["every configuration failed"]


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError):
        search.Workload(0, 0)
    with pytest.raises(ValueError, match="at least 10"):
        search.recommend(Session(Simulated(space(2))), list(space(2)), BASELINE, search.Workload(), confirm_rounds=3)
    with pytest.raises(ValueError, match="mode"):
        search.recommend(Session(Simulated(space(2))), list(space(2)), BASELINE, search.Workload(), mode="x")


def fake_work(tmp_path: Path) -> tuple[Path, Path]:
    """A finished build directory whose llama-bench replays the synthetic output, faster for `native`."""
    fixture = (Path(__file__).parent / "fixtures" / "tuner" / "synthetic_llama_bench.json").read_text()
    record: dict[str, dict[str, object]] = {"variants": {}}
    for name, divide in (("portable", 1), ("native", 2)):
        binary = tmp_path / "work" / name
        binary.parent.mkdir(exist_ok=True)
        rows = json.loads(fixture)
        for row in rows:
            row["samples_ns"] = [n // divide for n in row["samples_ns"]]
        binary.write_text(f"#!{sys.executable}\nprint({json.dumps(rows)!r})\n")
        binary.chmod(0o755)
        record["variants"][name] = {"status": "built", "binary": name, "options": {"GGML_CUDA": "OFF"}}
    (tmp_path / "work" / "builds.json").write_text(json.dumps(record))
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"synthetic, not a model")
    return tmp_path / "work", model


@pytest.mark.parametrize("command", ["bench", "recommend"])
def test_command_line_end_to_end(tmp_path: Path, command: str, capsys: pytest.CaptureFixture[str]) -> None:
    work, model = fake_work(tmp_path)
    arguments = [command, "--work", str(work), "--model", str(model), "--out", str(tmp_path / "out")]
    arguments += ["--batch", "512", "--ubatch", "128", "--threads", "1", "--flash-attn", "auto"]
    arguments += ["--rounds", "2"] if command == "bench" else ["--confirm-rounds", "10"]
    assert cli.main(arguments) == 0
    saved = json.loads((tmp_path / "out" / f"{command}.json").read_text())
    assert saved["models"]["tiny.gguf"]["bytes"] == 22 and len(saved["models"]["tiny.gguf"]["sha256"]) == 64
    if command == "bench":
        assert len(saved["samples"]) == 4
    else:
        report = saved["models_done"]["tiny.gguf"]
        assert report["winner"]["variant"] == "native"
        assert report["against_baseline"]["speedup"] == pytest.approx(2.0)
        assert "2.00x" in capsys.readouterr().out


def test_command_line_without_builds_explains_what_to_do(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["bench", "--work", str(tmp_path), "--model", "none.gguf"]) == 2
    assert "run `build` first" in capsys.readouterr().err
