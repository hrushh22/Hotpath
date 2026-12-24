"""Time the kernels against existing code, following evals/preregistration.md.

    python -m hotpath.kernels.bench --out results/kernels --name speed_t4
    python -m hotpath.kernels.bench --kernels K2 --out results/kernels --name w4_speed_t4  # needs bitsandbytes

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
WIDTHS = {"K1": 2048, "K2": 2048, "K3": 6144}  # Qwen3-1.7B hidden and intermediate sizes
W4_OUT = 6144  # K2 multiplies by the matrix that widens the hidden state
ROWS = {"K1": (1, 32, 128, 512, 2048), "K2": (1, 32, 128, 512), "K3": (1, 32, 128, 512, 2048)}
# generating text multiplies one row at a time, which is what K2 is for
PRIMARY_ROWS = {"K1": 512, "K2": 1, "K3": 512}
BASELINES = {
    "K1": ("compile", "eager"),
    "K2": ("bitsandbytes", "fp16", "unpack"),
    "K3": ("compile", "eager"),
}  # the primary baseline comes first
REPEATS = 3
MARGIN = 0.02


def verdict(ratios: list[Ratio]) -> str:
    """The pre-registered rule: every repeat has to agree, and by more than the margin."""
    if ratios and all(r.low > 1 + MARGIN for r in ratios):
        return "faster"
    if ratios and all(r.high < 1 - MARGIN for r in ratios):
        return "slower"
    return "no clear difference"


def w4_contenders(x: Any, dense: Any) -> dict[str, Callable[[], Any]]:
    import bitsandbytes as bnb
    import torch

    from hotpath.kernels import w4

    ours = w4.quantize(dense)
    theirs = bnb.nn.Linear4bit(dense.shape[1], dense.shape[0], bias=False, compute_dtype=x.dtype, quant_type="fp4")
    theirs.load_state_dict({"weight": dense.float().cpu()})
    theirs = theirs.cuda()  # this is where bitsandbytes packs the weights
    fp16 = dense.to(x.dtype)
    path = "row" if x.numel() == x.shape[-1] else "block"
    return {
        "bitsandbytes": lambda: theirs(x),
        "fp16": lambda: torch.nn.functional.linear(x, fp16),
        "unpack": lambda: w4.reference(x, ours),
        "hotpath": lambda: w4.linear(x, ours, path),
    }


def contenders(kernel: str, rows: int, dtype_name: str) -> dict[str, Callable[[], Any]]:
    import torch

    from hotpath.kernels import reference, rmsnorm, swiglu

    dtype = getattr(torch, dtype_name)
    width = WIDTHS[kernel]
    rng = torch.Generator("cuda").manual_seed(0)

    def tensor(*shape: int) -> Any:
        return torch.randn(*shape, device="cuda", generator=rng).to(dtype)

    if kernel == "K2":
        return w4_contenders(tensor(1, rows, width), tensor(W4_OUT, width) * 0.05)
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


def launches(run: Callable[[], Any]) -> list[str]:
    """Names of the GPU kernels one call starts, as PyTorch's profiler sees them."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    run()  # the first call can include compilation
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    events = [e.name for e in prof.events() if str(e.device_type).endswith("CUDA")]
    return [name[:120] for name in events if not name.startswith(("Memcpy", "Memset"))]


def one_repeat(kernel: str, rows: int, dtype: str, seed: int) -> dict[str, Any]:
    import torch

    from hotpath.measure.timing import CudaClock, measure

    with torch.inference_mode():
        runs = contenders(kernel, rows, dtype)
        times = measure(runs, CudaClock(), rounds=30, seed=seed)
        # after the timing, so that the profiler cannot disturb it
        return {"seconds": times, "launches": {name: launches(run) for name, run in runs.items()}}


def summarise(repeats: Sequence[Mapping[str, list[float]]], baselines: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for baseline in baselines:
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
    ap.add_argument("--kernels", nargs="+", default=["K1", "K3"], choices=list(WIDTHS))
    ap.add_argument("--dtypes", nargs="+", default=["float16"], choices=["float16", "bfloat16"])
    ap.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    cases = [(k, rows, dtype) for k in args.kernels for rows in ROWS[k] for dtype in args.dtypes]
    if args.repeat is not None:
        for kernel, rows, dtype in cases:
            print(MARK + json.dumps([kernel, rows, dtype, one_repeat(kernel, rows, dtype, args.repeat)]), flush=True)
        return
    samples: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {case: [] for case in cases}
    for repeat in range(REPEATS):
        command = [sys.executable, "-m", "hotpath.kernels.bench", "--kernels", *args.kernels]
        command += ["--dtypes", *args.dtypes, "--repeat", str(repeat)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            sys.exit(f"repeat {repeat} failed: {done.stderr[-3000:]}")
        for line in done.stdout.splitlines():
            if line.startswith(MARK):
                kernel, rows, dtype, found = json.loads(line.removeprefix(MARK))
                samples[kernel, rows, dtype].append(found)
        print(f"repeat {repeat + 1}/{REPEATS} done", flush=True)
    results = []
    for (kernel, rows, dtype), repeats in samples.items():
        if len(repeats) != REPEATS:
            sys.exit(f"{kernel} with {rows} rows has {len(repeats)} repeats, expected {REPEATS}")
        case = {"kernel": kernel, "rows": rows, "width": WIDTHS[kernel], "dtype": dtype}
        case["primary"] = rows == PRIMARY_ROWS[kernel] and dtype == "float16"
        seconds = [r["seconds"] for r in repeats]
        summary = summarise(seconds, BASELINES[kernel])
        results.append({**case, **summary, "launches": repeats[0]["launches"], "seconds": seconds})
        for against, outcome in summary.items():
            spread = ", ".join(f"{r['speedup']:.2f}" for r in outcome["repeats"])
            print(f"{kernel} rows={rows} {dtype} {against}: {spread}, {outcome['verdict']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"manifest": manifest.collect(), "results": results}
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
