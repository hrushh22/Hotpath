"""The numbers on the site and in the README. Every input here is synthetic."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hotpath import publish
from hotpath.kernels.bench import BASELINES, summarise, verdict
from hotpath.measure.stats import Ratio
from hotpath.tuner import search
from hotpath.tuner.bench import Config, Sample, Session


def write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def kernel_case(kernel: str, rows: int, costs: dict[str, float], primary: bool) -> dict[str, Any]:
    rng = np.random.default_rng(rows)
    seconds = [{n: list(c * rng.lognormal(0, 0.005, 30)) for n, c in costs.items()} for _ in range(3)]
    case = {"kernel": kernel, "rows": rows, "width": 2048, "dtype": "float16", "primary": primary}
    return {**case, **summarise(seconds, BASELINES[kernel]), "launches": {n: ["k"] for n in costs}, "seconds": seconds}


def serving_file(server: str, wall: float) -> dict[str, Any]:
    request = {"ok": True, "error": None, "ttft_s": 0.1, "tpot_s": 0.02, "latency_s": 1.0, "output_tokens": 128}
    rounds = [{"wall_s": wall + 0.01 * (i % 3), "requests": [request] * 4} for i in range(10)]
    return {"server": {"name": server, "format": "fp16"}, "complete": True, "levels": {"16": rounds}}


@pytest.fixture
def results(tmp_path: Path) -> Path:
    k1 = kernel_case("K1", 512, {"compile": 1.0e-4, "eager": 3e-4, "hotpath": 1.25e-4}, True)
    k2 = kernel_case("K2", 1, {"bitsandbytes": 2e-4, "fp16": 1.5e-4, "unpack": 3e-4, "hotpath": 1e-4}, True)
    write(tmp_path / "kernels/speed_t4.json", {"results": [k1]})
    write(tmp_path / "kernels/w4_speed_t4.json", {"results": [k2]})
    for number in (1, 2):
        write(tmp_path / f"serving/vllm_fp16_pass{number}.json", serving_file("vllm", 1.0))
        write(tmp_path / f"serving/llamacpp_fp16_pass{number}.json", serving_file("llama.cpp", 2.0))

    truth = {Config("avx2", "m", ubatch=u): 2.0 + u / 1e4 for u in (128, 512)}
    truth |= {Config("native", "m", ubatch=u): 1.0 + u / 1e4 for u in (128, 512)}
    rng = np.random.default_rng(0)

    def measure(config: Config) -> Sample:
        t = truth[config] * float(rng.lognormal(0, 0.005))
        return Sample(t / 2, t / 2, t)

    session = Session(measure)
    done = search.recommend(session, list(truth), Config("avx2", "m"), search.Workload(), mode="both")
    done["samples"] = session.records
    machine = {"gpus": [], "cpu_model": "Synthetic CPU"}
    write(tmp_path / "tuner/cpu.json", {"machine": machine, "models_done": {"m": done}})
    weaker = [
        {"config": {"model": "m", "variant": v}, "prompt_s": t, "gen_s": t + 0.01 * (i % 3)}
        for i in range(10)
        for v, t in (("portable", 20.0), ("avx2", 2.0))
    ]
    write(tmp_path / "tuner/cpu_reference.json", {"machine": machine, "samples": weaker})
    write(tmp_path / "tuner/smoke.json", {"machine": machine, "samples": []})  # a trial run is not a result
    return tmp_path


def test_every_part_is_read_and_the_verdicts_carry_over(results: Path) -> None:
    data = publish.collect(results)
    json.dumps(data, allow_nan=False)  # browsers refuse NaN
    k1, k2 = data["speed"]["rows"]
    assert k1["vs_compile"]["verdict"] == "slower" and k2["vs_bitsandbytes"]["verdict"] == "faster"
    assert k1["microseconds"]["hotpath"] == pytest.approx(125, rel=0.01)
    assert k1["gb_per_s"] == pytest.approx(512 * 2048 * 8 / 1.25e-4 / 1e9, rel=0.01)
    [machine] = data["tuner"]["machines"]
    [found] = machine["models"]
    [weaker] = machine["weaker"]
    assert weaker["variant"] == "portable" and weaker["slower"] == pytest.approx(10, rel=0.02)
    assert found["verdict"] == "faster" and found["winner"]["variant"] == "native"
    assert [b["config"]["variant"] for b in found["builds"]] == ["native", "avx2"]
    assert found["builds"][0]["config"]["ubatch"] == 128
    assert data["serving"]["primary"]["verdict"] == "faster"
    assert data["model"] is None


def test_readme_lists_primary_results_losses_included(results: Path) -> None:
    block = publish.readme_block(publish.collect(results))
    assert "against `torch.compile` | **slower** | 0.8" in block
    assert "**faster** | 2.0" in block
    assert "near-best" in block
    assert "Not measured yet: speed inside Qwen3-1.7B." in block


def test_serving_needs_both_passes(results: Path) -> None:
    (results / "serving/vllm_fp16_pass2.json").unlink()
    data = publish.collect(results)
    assert data["serving"]["primary"] is None
    assert "serving comparison" in publish.readme_block(data)


def test_no_results_says_so(tmp_path: Path) -> None:
    data = publish.collect(tmp_path)
    assert set(data.values()) == {None}
    assert "|" not in publish.readme_block(data)


def test_updating_the_readme_changes_only_the_block() -> None:
    old = f"top\n{publish.START}\nold\n{publish.END}\nbottom\n"
    new = publish.update_readme(old, f"{publish.START}\nnew\n{publish.END}")
    assert new == old.replace("old", "new")
    with pytest.raises(ValueError):
        publish.update_readme("no block", "x")


def test_margin_applies_to_the_tuner_too() -> None:
    assert verdict([Ratio(1.03, 1.01, 1.05, 20)]) == "no clear difference"


def test_a_server_that_fails_every_request_is_reported_not_hidden(results: Path) -> None:
    path = results / "serving/vllm_fp16_pass1.json"
    report = json.loads(path.read_text())
    for one in report["levels"]["16"]:
        for request in one["requests"]:
            request.update(ok=False, error="synthetic", output_tokens=0)
    write(path, report)
    data = publish.collect(results)
    json.dumps(data, allow_nan=False)
    run = next(r for r in data["serving"]["runs"] if r["server"] == "vllm" and r["pass"] == 1)
    assert run["levels"]["16"]["failed"] == 40 and run["levels"]["16"]["latency_p50"][0] is None
    assert data["serving"]["primary"]["verdict"].startswith("no result")
    assert "no result" in publish.readme_block(data)


def test_repeats_on_one_machine_share_a_line_and_must_agree(results: Path) -> None:
    source = json.loads((results / "tuner/cpu.json").read_text())
    (results / "tuner/cpu.json").unlink()
    (results / "tuner/cpu_reference.json").unlink()
    write(results / "tuner/box_1.json", source)
    write(results / "tuner/box_2.json", source)
    line = next(x for x in publish.readme_block(publish.collect(results)).splitlines() if "against the default" in x)
    assert "**faster**" in line and line.count("2.0") >= 2
    source["models_done"]["m"]["against_baseline"].update(speedup=1.0, low=0.99, high=1.01)
    write(results / "tuner/box_2.json", source)
    lines = [x for x in publish.readme_block(publish.collect(results)).splitlines() if "against the default" in x]
    assert len(lines) == 1 and "**no clear difference**" in lines[0]


def test_machine_names_are_readable() -> None:
    names = ("Intel(R) Xeon(R) Gold 6142 CPU @ 2.60GHz", "Intel(R) Xeon(R) CPU @ 2.20GHz", "AMD EPYC 7B12")
    shown = [publish.machine_name({"gpus": [], "cpu_model": n}) for n in names]
    assert shown == ["Intel Xeon Gold 6142 2.60 GHz", "Intel Xeon 2.20 GHz", "AMD EPYC 7B12"]


def test_placement_and_cpu_serving(results: Path) -> None:
    samples = [
        {"config": {"model": "m", "placement": p, "threads": t}, "prompt_s": s, "gen_s": s + 0.001 * i}
        for i in range(10)
        for p, t, s in (("any", 32, 2.0), ("one-cpu", 16, 1.0), ("interleave", 32, 3.0))
    ]
    test = {"prompt_tokens": 256, "generated_tokens": 64}
    machine = {"gpus": [], "cpu_model": "Synthetic CPU"}
    write(results / "tuner/server_cpu_placement.json", {"machine": machine, "test": test, "samples": samples})
    for number in (1, 2):
        write(results / f"serving/cpu/serving_default_pass{number}.json", serving_file("llama.cpp", 1.0))
        write(results / f"serving/cpu/serving_tuned_pass{number}.json", serving_file("llama.cpp", 2.0))
    data = publish.collect(results)
    [found] = data["placement"]["models"]
    assert found["verdict"] == "faster" and found["repeats"][0]["speedup"] == pytest.approx(2, rel=0.01)
    assert [a["placement"] for a in found["arms"]] == ["one-cpu", "any", "interleave"]
    assert data["serving_cpu"]["primary"]["verdict"] == "slower"
    assert len(data["serving"]["runs"]) == 4  # the CPU files stay out of the vLLM comparison
    block = publish.readme_block(data)
    assert "One CPU against both, m on Synthetic | **faster**" in block and "tuned for one request" in block
