"""Time the kernels against PyTorch eager and torch.compile, following evals/preregistration.md.

    python -m hotpath.kernels.bench --out results/kernels --name speed_t4

Each repeat runs in a fresh process, so compilation and memory layout can differ between repeats as they would for
a user.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hotpath.measure import manifest
from hotpath.measure.stats import Ratio, speedup

MARK = "HOTPATH_BENCH "
ROWS = (1, 32, 128, 512, 2048)
PRIMARY_ROWS = 512
WIDTHS = {"K1": 2048, "K3": 6144}  # Qwen3-1.7B hidden and intermediate sizes
BASELINES = ("eager", "compile")
REPEATS = 3
MARGIN = 0.02


def verdict(ratios: list[Ratio]) -> str:
    """The pre-registered rule: every repeat has to agree, and by more than the margin."""
    if ratios and all(r.low > 1 + MARGIN for r in ratios):
        return "faster"
    if ratios and all(r.high < 1 - MARGIN for r in ratios):
        return "slower"
    return "no clear difference"


def contenders(kernel: str, rows: int, dtype_name: str) -> dict[str, Callable[[], Any]]:
    import torch

    from hotpath.kernels import reference, rmsnorm, swiglu

    dtype = getattr(torch, dtype_name)
    width = WIDTHS[kernel]
    rng = torch.Generator("cuda").manual_seed(0)

    def tensor(*shape: int) -> Any:
        return torch.randn(*shape, device="cuda", generator=rng).to(dtype)

    args: tuple[Any, ...] = (tensor(1, rows, width), tensor(1, rows, width))
    eager: Callable[..., Any]
    ours: Callable[..., Any]
    if kernel == "K1":
        args = (*args, tensor(width))
        eager, ours = reference.residual_rmsnorm, rmsnorm.residual_rmsnorm
    else:
        eager, ours = reference.swiglu_gate, swiglu.swiglu_gate
    compiled = torch.compile(eager)
    return {"eager": lambda: eager(*args), "compile": lambda: compiled(*args), "hotpath": lambda: ours(*args)}


def one_repeat(kernel: str, rows: int, dtype: str, seed: int) -> dict[str, list[float]]:
    import torch

    from hotpath.measure.timing import CudaClock, measure

    with torch.inference_mode():
        return measure(contenders(kernel, rows, dtype), CudaClock(), rounds=30, seed=seed)


def summarise(repeats: Sequence[Mapping[str, list[float]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for baseline in BASELINES:
        ratios = [speedup(times[baseline], times["hotpath"], seed=i) for i, times in enumerate(repeats)]
        out[f"vs_{baseline}"] = {
            "verdict": verdict(ratios),
            "repeats": [{"speedup": r.speedup, "low": r.low, "high": r.high} for r in ratios],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/kernels"))
    ap.add_argument("--name", default="speed")
    ap.add_argument("--dtypes", nargs="+", default=["float16"], choices=["float16", "bfloat16"])
    ap.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    cases = [(k, rows, dtype) for k in WIDTHS for rows in ROWS for dtype in args.dtypes]
    if args.repeat is not None:
        for kernel, rows, dtype in cases:
            times = one_repeat(kernel, rows, dtype, args.repeat)
            print(MARK + json.dumps([kernel, rows, dtype, times]), flush=True)
        return
    samples: dict[tuple[str, int, str], list[Mapping[str, list[float]]]] = {case: [] for case in cases}
    for repeat in range(REPEATS):
        command = [sys.executable, "-m", "hotpath.kernels.bench", "--dtypes", *args.dtypes, "--repeat", str(repeat)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            sys.exit(f"repeat {repeat} failed: {done.stderr[-3000:]}")
        for line in done.stdout.splitlines():
            if line.startswith(MARK):
                kernel, rows, dtype, times = json.loads(line.removeprefix(MARK))
                samples[kernel, rows, dtype].append(times)
        print(f"repeat {repeat + 1}/{REPEATS} done", flush=True)
    results = []
    for (kernel, rows, dtype), repeats in samples.items():
        if len(repeats) != REPEATS:
            sys.exit(f"{kernel} with {rows} rows has {len(repeats)} repeats, expected {REPEATS}")
        case = {"kernel": kernel, "rows": rows, "width": WIDTHS[kernel], "dtype": dtype}
        case["primary"] = rows == PRIMARY_ROWS and dtype == "float16"
        results.append({**case, **summarise(repeats), "seconds": repeats})
        spread = [f"{r['speedup']:.2f}" for r in results[-1]["vs_compile"]["repeats"]]
        print(f"{kernel} rows={rows} {dtype}: vs compile {', '.join(spread)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"manifest": manifest.collect(), "results": results}
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
