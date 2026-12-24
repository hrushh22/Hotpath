"""What this machine has: CPU instruction sets, cores, memory and NVIDIA GPUs.

Anything that cannot be read is None or empty. A missing tool must never stop the run.
"""

from __future__ import annotations

import os
import platform
import re
from pathlib import Path
from typing import Any

from hotpath.measure import manifest

CPUINFO = Path("/proc/cpuinfo")
MEMINFO = Path("/proc/meminfo")

# macOS spells some x86 features differently from /proc/cpuinfo
MAC_NAMES = {"sse4.2": "sse4_2", "avx1.0": "avx", "avx512vnni": "avx512_vnni", "avx512bf16": "avx512_bf16"}
MAC_ARM_FEATURES = {"FEAT_DotProd": "asimddp", "FEAT_I8MM": "i8mm", "FEAT_BF16": "bf16", "FEAT_SME": "sme"}


def arch() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x86_64"
    if machine in ("arm64", "aarch64"):
        return "arm64"
    return machine


def cpu_flags() -> list[str]:
    """Feature names as /proc/cpuinfo writes them, on every system."""
    if platform.system() != "Darwin":
        return [str(f) for f in manifest.cpu()["flags"]]
    found: set[str] = set()
    for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
        for name in (manifest.run("sysctl", "-n", key) or "").lower().split():
            found.add(MAC_NAMES.get(name, name))
    for feature, name in MAC_ARM_FEATURES.items():
        if manifest.run("sysctl", "-n", f"hw.optional.arm.{feature}") == "1":
            found.add(name)
    return sorted(found)


def parse_lscpu_cores(text: str) -> int | None:
    """Unique (core, socket) pairs from `lscpu -p=Core,Socket`."""
    pairs = {line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")}
    return len(pairs) or None


def parse_cpuinfo_cores(text: str) -> int | None:
    pairs: set[tuple[str, str]] = set()
    socket = "0"
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "physical id":
            socket = value.strip()
        elif key.strip() == "core id":
            pairs.add((socket, value.strip()))
    return len(pairs) or None


def physical_cores() -> int | None:
    if platform.system() == "Darwin":
        out = manifest.run("sysctl", "-n", "hw.physicalcpu")
        return int(out) if out and out.isdigit() else None
    if CPUINFO.exists() and (count := parse_cpuinfo_cores(CPUINFO.read_text())):
        return count
    # ARM kernels leave core ids out of cpuinfo
    out = manifest.run("lscpu", "-p=Core,Socket")
    return parse_lscpu_cores(out) if out else None


def usable_cores() -> int | None:
    """Containers can be limited to fewer cores than the machine has."""
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity else os.cpu_count()


def memory_bytes() -> int | None:
    if MEMINFO.exists():
        match = re.search(r"^MemTotal:\s+(\d+) kB", MEMINFO.read_text(), re.MULTILINE)
        return int(match[1]) * 1024 if match else None
    out = manifest.run("sysctl", "-n", "hw.memsize")
    return int(out) if out and out.isdigit() else None


def gpus() -> list[dict[str, str | None]]:
    try:
        found: list[dict[str, str | None]] = [dict(gpu) for gpu in manifest.gpus()]
    except ValueError:  # nvidia-smi printed something that is not the table we asked for
        return []
    caps = (manifest.run("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader") or "").split()
    for i, gpu in enumerate(found):
        cap = caps[i] if i < len(caps) else ""
        gpu["compute_capability"] = cap if re.fullmatch(r"\d+\.\d+", cap) else None
    return found


def detect() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "arch": arch(),
        "cpu_model": manifest.cpu()["model"],
        "cpu_flags": cpu_flags(),
        "physical_cores": physical_cores(),
        "logical_cores": os.cpu_count(),
        "usable_cores": usable_cores(),
        "memory_bytes": memory_bytes(),
        "gpus": gpus(),
        "nvcc": find_nvcc(),
    }


def find_nvcc() -> str | None:
    """Version line of the CUDA compiler. Cloud images often leave it off PATH."""
    out = manifest.run("nvcc", "--version") or manifest.run("/usr/local/cuda/bin/nvcc", "--version")
    return out.splitlines()[-1] if out else None
