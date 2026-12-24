"""Feasibility check: what does this machine let us build, run and profile?

    python -m hotpath.probe --out results/probe

Each check runs in its own process with a time limit, so a compiler crash or a hang is recorded as a result instead
of ending the run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hotpath.measure import manifest

MARK = "HOTPATH_RESULT "


def check_torch() -> dict[str, Any]:
    import torch

    x = torch.randn(256, 256, device="cuda")
    return {
        "ok": bool(torch.isfinite(x @ x).all()),
        "cuda": torch.version.cuda,
        "built_for": torch.cuda.get_arch_list(),
        "capability": list(torch.cuda.get_device_capability()),
        "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
    }


def check_compile() -> dict[str, Any]:
    import torch

    def fn(x: Any, y: Any) -> Any:
        return torch.nn.functional.silu(x) * y + x

    x, y = (torch.randn(1000, 1001, device="cuda", dtype=torch.float16) for _ in range(2))
    error = (torch.compile(fn)(x, y) - fn(x, y)).abs().max().item()
    return {"ok": error < 0.02, "max_error": error}


def check_triton() -> dict[str, Any]:
    """The scaled add from hotpath.kernels.add against PyTorch, on sizes around the block boundary."""
    import torch

    from hotpath.kernels.add import scaled_add

    errors: dict[str, dict[str, Any]] = {}
    for name in ("float32", "float16", "bfloat16"):
        dtype = getattr(torch, name)
        worst = 0.0
        try:
            for n in (1, 1023, 1024, 1025, 98_432):
                x, y = (torch.randn(n, device="cuda", dtype=dtype) for _ in range(2))
                expected = (x.float() + 0.5 * y.float()).to(dtype)
                worst = max(worst, (scaled_add(x, y, 0.5) - expected).abs().max().item())
            errors[name] = {"ok": worst == 0.0, "max_error": worst}
        except Exception as exc:
            errors[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    return {"ok": errors["float32"]["ok"] and errors["float16"]["ok"], "dtypes": errors}


def check_bandwidth() -> dict[str, Any]:
    """Peak memory speed we can reach: two reads and one write per element, far bigger than the cache."""
    import numpy as np
    import torch

    from hotpath.kernels.add import scaled_add
    from hotpath.measure.timing import CudaClock, measure

    n = 1 << 26
    x, y = (torch.randn(n, device="cuda") for _ in range(2))
    out = torch.empty_like(x)
    times = measure({"triad": lambda: scaled_add(x, y, 0.5, out=out)}, CudaClock(), rounds=20)["triad"]
    return {"ok": True, "gb_per_s_median": 3 * 4 * n / float(np.median(times)) / 1e9, "seconds": times}


def check_same_code() -> dict[str, Any]:
    """Time one kernel against itself. An honest method finds no difference about 95% of the time."""
    import torch

    from hotpath.kernels.add import scaled_add
    from hotpath.measure.stats import speedup
    from hotpath.measure.timing import CudaClock, measure

    x, y = (torch.randn(1 << 20, device="cuda") for _ in range(2))
    out = torch.empty_like(x)

    def fn() -> Any:
        return scaled_add(x, y, 0.5, out=out)

    trials = 40
    ratios = []
    for seed in range(trials):
        times = measure({"a": fn, "b": fn}, CudaClock(), rounds=30, seed=seed)
        ratios.append(speedup(times["a"], times["b"], seed=seed))
    false_alarms = sum(r.verdict != "no clear difference" for r in ratios)
    # with a true 5% rate, more than 5 of 40 happens in under 2% of runs
    return {
        "ok": false_alarms <= 5,
        "false_alarms": false_alarms,
        "trials": trials,
        "ratios": [[r.speedup, r.low, r.high] for r in ratios],
    }


def check_profiler() -> dict[str, Any]:
    """Can PyTorch's profiler see individual kernels?"""
    import torch
    from torch.profiler import ProfilerActivity, profile

    x = torch.randn(1 << 20, device="cuda")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        (x * 2 + 1).sum().item()
    kernels = sorted({e.name for e in prof.events() if str(e.device_type).endswith("CUDA")})
    return {"ok": bool(kernels), "kernels": kernels[:20]}


def check_tools() -> dict[str, Any]:
    """Compilers, NVIDIA profilers, and whether the driver limits GPU counters to administrators."""
    versions = {}
    for tool in ("nvcc", "cmake", "ninja", "g++", "clang", "nsys", "ncu"):
        out = manifest.run(tool, "--version") or manifest.run(f"/usr/local/cuda/bin/{tool}", "--version")
        versions[tool] = out.splitlines()[-1] if out else None
    params = Path("/proc/driver/nvidia/params")
    lines = params.read_text().splitlines() if params.exists() else []
    admin_only = next((line.split(":")[1].strip() for line in lines if line.startswith("RmProfilingAdminOnly")), None)
    return {"ok": True, "versions": versions, "counters_admin_only": admin_only}


CHECKS: dict[str, tuple[Callable[[], dict[str, Any]], int]] = {
    "torch": (check_torch, 180),
    "compile": (check_compile, 300),
    "triton": (check_triton, 300),
    "bandwidth": (check_bandwidth, 300),
    "same_code": (check_same_code, 600),
    "profiler": (check_profiler, 180),
    "tools": (check_tools, 120),
}


def isolated(command: list[str], timeout: float) -> dict[str, Any]:
    """Run a check in its own process and return its result, or how it failed."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {timeout} s"}
    for line in done.stdout.splitlines():
        if line.startswith(MARK):
            result: dict[str, Any] = json.loads(line.removeprefix(MARK))
            return result
    return {"ok": False, "error": f"exit code {done.returncode}: {done.stderr.strip()[-1500:]}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/probe"))
    ap.add_argument("--name", default="probe")
    ap.add_argument("--check", choices=list(CHECKS), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.check:
        print(MARK + json.dumps(CHECKS[args.check][0]()), flush=True)
        return
    report: dict[str, Any] = {"manifest": manifest.collect(), "checks": {}}
    for name, (_, timeout) in CHECKS.items():
        result = isolated([sys.executable, "-m", "hotpath.probe", "--check", name], timeout)
        report["checks"][name] = result
        print(f"{name}: {'ok' if result['ok'] else 'FAILED ' + str(result.get('error', ''))[-300:]}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
