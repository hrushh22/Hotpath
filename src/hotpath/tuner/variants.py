"""The ways we compile llama.cpp.

Option names were read from ggml/CMakeLists.txt, ggml/src/ggml-cpu/CMakeLists.txt, ggml/src/ggml-cuda/CMakeLists.txt
and docs/build.md at the commit in LLAMA_COMMIT. Check them again before moving the pin.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

LLAMA_REPOSITORY = "https://github.com/ggml-org/llama.cpp"
LLAMA_TAG = "v1.2.0"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"

COMMON = {
    "CMAKE_BUILD_TYPE": "Release",
    "LLAMA_BUILD_IS_DEV": "OFF",  # we build a release tag
    "BUILD_SHARED_LIBS": "OFF",  # each binary then stands alone
    "LLAMA_BUILD_TESTS": "OFF",
    "LLAMA_BUILD_EXAMPLES": "OFF",
    "LLAMA_BUILD_SERVER": "OFF",
    "LLAMA_BUILD_APP": "OFF",
    "GGML_CCACHE": "OFF",  # a warm cache would make build times meaningless
    "GGML_METAL": "OFF",  # macOS turns these two on by default; CPU variants must be CPU only
    "GGML_BLAS": "OFF",
}

ISA_OPTIONS = (
    "GGML_SSE42",
    "GGML_AVX",
    "GGML_AVX2",
    "GGML_BMI2",
    "GGML_FMA",
    "GGML_F16C",
    "GGML_AVX_VNNI",
    "GGML_AVX512",
    "GGML_AVX512_VBMI",
    "GGML_AVX512_VNNI",
    "GGML_AVX512_BF16",
    "GGML_AMX_TILE",
    "GGML_AMX_INT8",
    "GGML_AMX_BF16",
)

_SSE42 = ("GGML_SSE42",)
_AVX = (*_SSE42, "GGML_AVX")
_AVX2 = (*_AVX, "GGML_AVX2", "GGML_BMI2", "GGML_FMA", "GGML_F16C")
_AVX512 = (*_AVX2, "GGML_AVX512")
_VNNI = (*_AVX512, "GGML_AVX512_VNNI")

_SSE42_CPU = ("sse4_2",)
_AVX_CPU = (*_SSE42_CPU, "avx")
_AVX2_CPU = (*_AVX_CPU, "avx2", "bmi2", "fma", "f16c")
_AVX512_CPU = (*_AVX2_CPU, "avx512f", "avx512cd", "avx512vl", "avx512dq", "avx512bw")
_VNNI_CPU = (*_AVX512_CPU, "avx512_vnni")

# level name: (options switched on, CPU flags the machine needs to run the result)
X86_LEVELS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "sse42": (_SSE42, _SSE42_CPU),
    "avx": (_AVX, _AVX_CPU),
    "avx2": (_AVX2, _AVX2_CPU),
    "avxvnni": ((*_AVX2, "GGML_AVX_VNNI"), (*_AVX2_CPU, "avx_vnni")),
    "avx512": (_AVX512, _AVX512_CPU),
    "avx512vbmi": ((*_AVX512, "GGML_AVX512_VBMI"), (*_AVX512_CPU, "avx512vbmi")),
    "avx512vnni": (_VNNI, _VNNI_CPU),
    "avx512bf16": ((*_VNNI, "GGML_AVX512_BF16"), (*_VNNI_CPU, "avx512_bf16")),
    "amx": (
        (*_VNNI, "GGML_AMX_TILE", "GGML_AMX_INT8", "GGML_AMX_BF16"),
        (*_VNNI_CPU, "amx_tile", "amx_int8", "amx_bf16"),
    ),
}


@dataclass(frozen=True)
class Variant:
    name: str
    options: Mapping[str, str]
    cuda: bool = False
    skip: str | None = None  # why this machine cannot build or run it


def _isa(enabled: tuple[str, ...]) -> dict[str, str]:
    """Every option is set, because GGML_NATIVE=OFF alone still turns on everything up to AVX2."""
    return {name: "ON" if name in enabled else "OFF" for name in ISA_OPTIONS}


def _missing(flags: set[str], needed: tuple[str, ...]) -> str | None:
    lacking = [f for f in needed if f not in flags]
    return f"CPU lacks {', '.join(lacking)}" if lacking else None


def plan(machine: Mapping[str, Any]) -> list[Variant]:
    """Every variant for this machine, including the skipped ones and why."""
    x86 = machine["arch"] == "x86_64"
    flags = set(machine["cpu_flags"])
    cpu = {**COMMON, "GGML_CUDA": "OFF", "GGML_NATIVE": "OFF"}
    found = [Variant("portable", {**cpu, **(_isa(()) if x86 else {})})]
    for level, (enabled, needed) in X86_LEVELS.items():
        skip = _missing(flags, needed) if x86 else f"x86 instruction levels do not apply to {machine['arch']}"
        found.append(Variant(level, {**cpu, **_isa(enabled)}, skip=skip))
    found.append(Variant("native", {**COMMON, "GGML_CUDA": "OFF", "GGML_NATIVE": "ON"}))

    gpu = machine["gpus"][0] if machine["gpus"] else None
    no_cuda: str | None = None
    if gpu is None:
        no_cuda = "no NVIDIA GPU found"
    elif not machine["nvcc"]:
        no_cuda = "CUDA compiler nvcc not found"
    # both CUDA builds use the same CPU code, so that only the GPU code differs between them
    host: dict[str, str] = {}
    if x86:
        best = next((n for n in ("avx2", "avx", "sse42") if not _missing(flags, X86_LEVELS[n][1])), None)
        host = _isa(X86_LEVELS[best][0] if best else ())
    cuda = {**COMMON, "GGML_CUDA": "ON", "GGML_NATIVE": "OFF", **host}
    found.append(Variant("cuda-all", cuda, cuda=True, skip=no_cuda))
    capability = gpu.get("compute_capability") if gpu else None
    if capability:
        only = {**cuda, "CMAKE_CUDA_ARCHITECTURES": f"{capability.replace('.', '')}-real"}
        found.append(Variant("cuda-this-gpu", only, cuda=True, skip=no_cuda))
    else:
        found.append(Variant("cuda-this-gpu", cuda, cuda=True, skip=no_cuda or "GPU compute capability unknown"))
    return found
