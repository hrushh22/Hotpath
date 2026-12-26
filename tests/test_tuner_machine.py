import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from hotpath.measure import manifest
from hotpath.tuner import build, detect, variants

XEON = [
    *("sse4_2", "avx", "avx2", "bmi2", "fma", "f16c"),
    *("avx512f", "avx512cd", "avx512vl", "avx512dq", "avx512bw", "avx512_vnni"),
]


def machine(arch: str = "x86_64", flags: Sequence[str] = XEON, gpu: str | None = "7.5") -> dict[str, Any]:
    gpus = [] if gpu is None else [{"name": "synthetic GPU", "compute_capability": gpu}]
    return {"arch": arch, "cpu_flags": list(flags), "gpus": gpus, "nvcc": "release 12" if gpu else None}


def by_name(found: list[variants.Variant]) -> dict[str, variants.Variant]:
    return {v.name: v for v in found}


def test_portable_switches_every_instruction_set_off() -> None:
    portable = by_name(variants.plan(machine()))["portable"]
    assert portable.options["GGML_NATIVE"] == "OFF"
    assert all(portable.options[name] == "OFF" for name in variants.ISA_OPTIONS)


def test_levels_the_cpu_lacks_are_skipped_with_a_reason() -> None:
    plan = by_name(variants.plan(machine()))
    assert plan["avx512vnni"].skip is None
    assert plan["avx512vnni"].options["GGML_AVX512_VNNI"] == "ON"
    assert plan["avx512vnni"].options["GGML_AMX_TILE"] == "OFF"
    assert plan["amx"].skip == "CPU lacks amx_tile, amx_int8, amx_bf16"
    assert "avx512_bf16" in str(plan["avx512bf16"].skip)


def test_the_two_cuda_builds_differ_only_in_gpu_architecture() -> None:
    plan = by_name(variants.plan(machine()))
    every, this = dict(plan["cuda-all"].options), dict(plan["cuda-this-gpu"].options)
    assert this.pop("CMAKE_CUDA_ARCHITECTURES") == "75-real"
    assert every == this
    assert every["GGML_AVX2"] == "ON" and every["GGML_AVX512"] == "OFF"


@pytest.mark.parametrize("arch", ["x86_64", "arm64"])
def test_no_gpu_skips_cuda_and_keeps_cpu_builds(arch: str) -> None:
    plan = by_name(variants.plan(machine(arch=arch, gpu=None)))
    assert plan["cuda-all"].skip == plan["cuda-this-gpu"].skip == "no NVIDIA GPU found"
    assert plan["portable"].skip is None and plan["native"].skip is None
    if arch == "arm64":
        assert "do not apply" in str(plan["avx2"].skip)
        assert not set(plan["portable"].options) & set(variants.ISA_OPTIONS)


def test_missing_tools_give_null_and_no_crash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(manifest, "run", lambda *a, **k: None)
    monkeypatch.setattr(detect, "CPUINFO", tmp_path / "absent")
    monkeypatch.setattr(detect, "MEMINFO", tmp_path / "absent")
    found = detect.detect()
    assert found["memory_bytes"] is None and found["gpus"] == [] and found["nvcc"] is None
    json.dumps(found)


def test_gpu_capability_is_read_and_junk_output_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    table = {"name,": "synthetic, 1, 16 GiB, 1, 1, 70 W", "compute_cap": "7.5"}

    def fake(*command: str, **_: Any) -> str | None:
        return next(v for k, v in table.items() if k in command[1])

    monkeypatch.setattr(manifest, "run", fake)
    assert detect.gpus()[0]["compute_capability"] == "7.5"
    table["compute_cap"] = "[N/A]"
    assert detect.gpus()[0]["compute_capability"] is None
    table["name,"] = "driver not loaded"
    assert detect.gpus() == []


def test_core_counts_are_parsed() -> None:
    cpuinfo = "physical id : 0\ncore id : 0\n\nphysical id : 0\ncore id : 0\n\nphysical id : 0\ncore id : 1\n"
    assert detect.parse_cpuinfo_cores(cpuinfo) == 2
    assert detect.parse_cpuinfo_cores("processor : 0\n") is None
    assert detect.parse_lscpu_cores("# Core,Socket\n0,0\n0,0\n1,0\n") == 2


class FakeTools:
    """Stands in for git and cmake. `broken` names a build directory whose compile fails."""

    def __init__(self, broken: str = "", head: str = variants.LLAMA_COMMIT) -> None:
        self.broken, self.head = broken, head
        self.commands: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        words = list(command)
        self.commands.append(words)
        out, code = "", 0
        if "rev-parse" in words:
            out = self.head
        elif words[:2] == ["cmake", "--version"]:
            out = "cmake version 0.0 (synthetic)"
        elif words[:2] == ["cmake", "--build"]:
            directory = Path(words[2])
            if directory.name == self.broken:
                code = 1
            else:
                (directory / "bin").mkdir(parents=True)
                (directory / "bin" / "llama-bench").write_text("")
                compiler = directory / "CMakeFiles" / "0.0" / "CMakeCXXCompiler.cmake"
                compiler.parent.mkdir(parents=True)
                compiler.write_text('set(CMAKE_CXX_COMPILER_ID "GNU")\nset(CMAKE_CXX_COMPILER_VERSION "11.4.0")\n')
        return subprocess.CompletedProcess(words, code, out, "synthetic compile error" if code else "")


def test_build_records_flags_compiler_and_failures(tmp_path: Path) -> None:
    tools = FakeTools(broken="native")
    record = build.build_all(tmp_path, variants.plan(machine(gpu=None)), jobs=2, run=tools, log=lambda _: None)
    portable = record["variants"]["portable"]
    assert portable["status"] == "built" and portable["options"]["GGML_NATIVE"] == "OFF"
    assert portable["compilers"] == {"CXX": "GNU 11.4.0"}
    assert portable["build_seconds"] >= 0 and portable["binary"] == "builds/portable/bin/llama-bench"
    assert record["variants"]["native"]["status"] == "failed"
    assert "synthetic compile error" in record["variants"]["native"]["reason"]
    assert record["variants"]["cuda-all"] == {"status": "skipped", "reason": "no NVIDIA GPU found"}
    assert build.load_record(tmp_path) == record

    again = FakeTools()
    build.build_all(tmp_path, variants.plan(machine(gpu=None)), jobs=2, run=again, log=lambda _: None)
    built = [Path(c[2]).name for c in again.commands if c[:2] == ["cmake", "--build"]]
    assert built == ["native"]  # only what failed before is compiled again


def test_the_driver_library_is_found_and_only_given_to_cuda_builds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    maps = tmp_path / "maps"
    maps.write_text("7f00 r-xp 0 08:01 1 /usr/lib/libc.so.6\n7f01 r-xp 0 08:01 2      /opt/nvidia/libcuda.so.580.1\n")
    monkeypatch.setattr("ctypes.CDLL", lambda name: None)
    assert build.driver_library(maps) == "/opt/nvidia/libcuda.so.580.1"
    plan = by_name(variants.plan(machine()))
    option = "-DCUDA_cuda_driver_LIBRARY=/x/libcuda.so.1"
    assert option in build.configure_command(tmp_path, tmp_path, plan["cuda-all"], "/x/libcuda.so.1")
    assert option not in build.configure_command(tmp_path, tmp_path, plan["avx2"], "/x/libcuda.so.1")

    def missing(name: str) -> None:
        raise OSError(name)

    monkeypatch.setattr("ctypes.CDLL", missing)
    assert build.driver_library(maps) is None


def test_wrong_commit_is_refused(tmp_path: Path) -> None:
    with pytest.raises(build.BuildError, match="expected"):
        build.fetch_source(tmp_path / "src", FakeTools(head="0" * 40))


def test_missing_program_is_a_failed_command_not_a_crash() -> None:
    assert build.execute(["hotpath-no-such-command"]).returncode == 127
