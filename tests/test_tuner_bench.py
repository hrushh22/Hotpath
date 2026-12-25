import json
import sys
from pathlib import Path

import pytest

from hotpath.tuner.bench import BenchError, Config, LlamaBench, Sample, Session, make_configs, parse_output

FIXTURES = Path(__file__).parent / "fixtures" / "tuner"


def test_median_seconds_are_read_from_each_test() -> None:
    text = (FIXTURES / "synthetic_llama_bench.json").read_text()
    assert parse_output(text, 512, 128) == (2.0, 4.0)


@pytest.mark.parametrize(
    "text",
    [
        (FIXTURES / "truncated.json").read_text(),
        "",
        "[]",
        "{}",
        '[{"n_prompt": 512, "n_gen": 0, "samples_ns": []}]',
        '[{"n_prompt": 512, "n_gen": 0, "samples_ns": [-1]}]',
        '[{"n_prompt": 512, "n_gen": 0, "samples_ns": ["x"]}]',
    ],
)
def test_malformed_output_is_an_error(text: str) -> None:
    with pytest.raises(BenchError, match="bad output"):
        parse_output(text, 512, 128)


def test_output_from_another_commit_is_refused() -> None:
    text = (FIXTURES / "synthetic_llama_bench.json").read_text().replace("7b923e60a", "0000000")
    with pytest.raises(BenchError, match="wrong build"):
        parse_output(text, 512, 128)


def fake_binary(tmp_path: Path, body: str) -> LlamaBench:
    """A script in place of llama-bench."""
    script = tmp_path / "llama-bench"
    script.write_text(f"#!{sys.executable}\nimport sys, time\n{body}\n")
    script.chmod(0o755)
    return LlamaBench({"portable": script}, {"m.gguf": tmp_path / "m.gguf"}, timeout=20)


CONFIG = Config("portable", "m.gguf")


def test_the_command_uses_the_llama_bench_flags(tmp_path: Path) -> None:
    command = fake_binary(tmp_path, "").command(Config("portable", "m.gguf", 512, 128, 2, "off", 0))
    assert " ".join(command[3:]) == "-p 512 -n 128 -r 1 -b 512 -ub 128 -t 2 -fa off -ngl 0 -o json"


def test_a_good_run(tmp_path: Path) -> None:
    fixture = str(FIXTURES / "synthetic_llama_bench.json")
    sample = fake_binary(tmp_path, f"print(open({fixture!r}).read())")(CONFIG)
    assert (sample.prompt_s, sample.gen_s) == (2.0, 4.0) and sample.wall_s > 0


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        ("import os; os.abort()", "crash"),
        ("sys.exit('error: failed to load model')", "crash"),
        ("sys.exit('CUDA error: out of memory')", "out of memory"),
        ("sys.exit('ggml: failed to allocate buffer')", "out of memory"),
        ("import os; os.kill(os.getpid(), 9)", "out of memory"),
        ("print('[')", "bad output"),
    ],
)
def test_failures_are_named(tmp_path: Path, body: str, kind: str) -> None:
    with pytest.raises(BenchError) as caught:
        fake_binary(tmp_path, body)(CONFIG)
    assert caught.value.kind == kind


def test_a_hang_and_a_missing_binary(tmp_path: Path) -> None:
    bench = fake_binary(tmp_path, "time.sleep(30)")
    bench.timeout = 0.5
    with pytest.raises(BenchError, match="timeout"):
        bench(CONFIG)
    bench.binaries = {"portable": tmp_path / "absent"}
    with pytest.raises(BenchError, match="crash"):
        bench(CONFIG)


def test_cpu_builds_get_no_gpu_layers_and_oversized_ubatch_is_dropped() -> None:
    found = make_configs(
        {"portable": False, "cuda-all": True},
        "m.gguf",
        batches=[256],
        ubatches=[128, 512],
        threads=[4],
        flash_attn=["auto"],
        gpu_layers=[-1, 10],
    )
    assert [(c.variant, c.gpu_layers) for c in found] == [("portable", 0), ("cuda-all", -1), ("cuda-all", 10)]
    assert all(c.ubatch == 128 for c in found)


def test_rounds_are_interleaved_and_a_failed_config_is_not_retried() -> None:
    order: list[str] = []

    def measure(config: Config) -> Sample:
        order.append(config.variant)
        if config.variant == "bad":
            raise BenchError("crash", "synthetic")
        return Sample(1, 1, 1)

    configs = [Config(name, "m") for name in ("a", "b", "c", "bad")]
    session = Session(measure)
    for _ in range(20):
        session.round(configs, "bench")
    assert order.count("bad") == 1 and order.count("a") == 20
    rounds = {tuple(r["config"]["variant"] for r in session.records if r["round"] == i) for i in range(1, 20)}
    assert len(rounds) > 1
    assert session.failures()[0]["reason"] == "crash: synthetic"
    assert len(session.records) == 61
    json.dumps(session.records)


def test_placement_runs_through_numactl_and_does_not_map_the_file(tmp_path: Path) -> None:
    bench = fake_binary(tmp_path, "")
    options = {"batches": [2048], "ubatches": [512], "threads": [16, 32], "flash_attn": ["auto"], "gpu_layers": [-1]}
    plain = make_configs({"portable": False}, "m.gguf", **options)  # type: ignore[arg-type]
    placed = make_configs({"portable": False}, "m.gguf", **options, placements=["any", "one-cpu"])  # type: ignore[arg-type]
    assert len(plain) == 2 and len(placed) == 4
    assert "-lm" not in bench.command(plain[0]) and "on=" not in plain[0].label
    commands = {c.placement: bench.command(c) for c in placed}
    assert commands["one-cpu"][:3] == ["numactl", "--cpunodebind=0", "--membind=0"]
    assert commands["any"][0] == commands["one-cpu"][3]
    assert all(c[-2:] == ["-lm", "none"] for c in commands.values())
