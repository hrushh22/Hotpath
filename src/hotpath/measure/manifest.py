"""What a result was measured on. Saved next to every result file."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ("numpy", "torch", "triton", "transformers", "vllm", "bitsandbytes")
GPU_FIELDS = ("name", "driver_version", "memory.total", "clocks.max.sm", "clocks.max.mem", "power.limit")


def run(*command: str, timeout: float = 30) -> str | None:
    """Output of a command, or None if it is missing, fails or hangs."""
    if shutil.which(command[0]) is None:
        return None
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def cpu() -> dict[str, Any]:
    info: dict[str, Any] = {"machine": platform.machine(), "logical_cores": os.cpu_count(), "model": None, "flags": []}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                info["model"] = value.strip()
            elif key.strip() in ("flags", "Features"):
                info["flags"] = sorted(value.split())
                break
    else:
        info["model"] = run("sysctl", "-n", "machdep.cpu.brand_string")
    return info


def gpus() -> list[dict[str, str]]:
    out = run("nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader")
    if not out:
        return []
    return [dict(zip(GPU_FIELDS, (v.strip() for v in line.split(",")), strict=True)) for line in out.splitlines()]


def collect(seed: int | None = None) -> dict[str, Any]:
    """The hostname and user name are left out on purpose: result files are public."""
    return {
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": os.environ.get("HOTPATH_COMMIT") or run("git", "rev-parse", "HEAD"),
        "arguments": sys.argv[1:],
        "seed": seed,
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
        "cpu": cpu(),
        "gpus": gpus(),
    }
