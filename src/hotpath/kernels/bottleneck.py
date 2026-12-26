"""Where the time goes when Qwen3-1.7B writes text: the GPU's work, or the Python that starts it?

    python -m hotpath.kernels.bottleneck --model /tmp/models/base --out results/kernels --name bottleneck_t4

Descriptive, and run after the speed results, to explain them. The measurements:
- seconds per token without a profiler
- how much of that time passes before the last launch: when it is nearly all, the processor sets the pace
- the GPU's clock speed and power while each variant runs, because the GPU changes its clock by itself
- the GPU's busy time and launches per token, from PyTorch's profiler. This comes last, because the profiler slows down
  everything after it. The attention kernel is the same in every variant, so its time shows the effect of the clock.
- the processor time to start each operation once, without waiting for the GPU
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from hotpath.kernels.model import DECODE_START, DECODE_STEPS, TEXT, fuse, share_weights, use_w4
from hotpath.measure import manifest

ROUNDS = 10
PROFILED = 6
SAME_EVERYWHERE = "fmha"  # PyTorch's attention kernel
QUEUED = 100  # few enough launches that the GPU's queue never fills up and makes the processor wait


def gpu_work(events: Iterable[tuple[str, float]], tokens: int, top: int = 8) -> dict[str, Any]:
    """Busy time and launches per token from (kernel name, microseconds) pairs, with the largest kernels by name."""
    totals: dict[str, list[float]] = {}
    for name, microseconds in events:
        if not name.startswith(("Memcpy", "Memset")):
            totals.setdefault(name[:80], []).append(microseconds)
    largest = sorted(totals, key=lambda n: -sum(totals[n]))[:top]
    same = sum(sum(times) for name, times in totals.items() if name.startswith(SAME_EVERYWHERE))
    return {
        "gpu_ms_per_token": sum(map(sum, totals.values())) / 1000 / tokens,
        "attention_ms_per_token": same / 1000 / tokens,
        "launches_per_token": sum(map(len, totals.values())) / tokens,
        "largest": {
            n: {"ms_per_token": sum(totals[n]) / 1000 / tokens, "launches_per_token": len(totals[n]) / tokens}
            for n in largest
        },
    }


def median_columns(text: str) -> list[float]:
    """Median of each column of nvidia-smi's output. The last line can be cut off when it is stopped."""
    rows = [line.split(",") for line in text.splitlines()[:-1]]
    return [float(np.median([float(row[i]) for row in rows])) for i in range(len(rows[0]))]


def clock_and_power(fn: Callable[[], Any], calls: int = 6) -> dict[str, float]:
    """What nvidia-smi reports while `fn` runs, five times a second. The first call is left out."""
    fn()
    query = [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=clocks.sm,power.draw",
        "--format=csv,noheader,nounits",
        "-lms",
        "200",
    ]
    smi = subprocess.Popen(query, stdout=subprocess.PIPE, text=True)
    try:
        for _ in range(calls):
            fn()
    finally:
        smi.terminate()
    clock, power = median_columns(smi.communicate()[0])
    return {"clock_mhz": clock, "power_w": power}


def launch_cost(fn: Callable[[], Any]) -> float:
    """Median processor microseconds to start `fn` once."""
    import torch

    fn()
    found = []
    for _ in range(30):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(QUEUED):
            fn()
        found.append((time.perf_counter() - start) / QUEUED * 1e6)
    torch.cuda.synchronize()
    return float(np.median(found))


def launch_costs() -> dict[str, float]:
    """One row through each operation, at the sizes of Qwen3-1.7B."""
    import torch

    from hotpath.kernels import reference, rmsnorm, swiglu, w4

    def tensor(*shape: int) -> Any:
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    x, y, scale, gate, up = tensor(1, 1, 2048), tensor(1, 1, 2048), tensor(2048), tensor(1, 1, 6144), tensor(1, 1, 6144)
    dense = tensor(6144, 2048) * 0.05
    packed = w4.quantize(dense)
    runs = {
        "matrix multiply, PyTorch fp16": lambda: torch.nn.functional.linear(x, dense),
        "matrix multiply, K2": lambda: w4.linear(x, packed),
        "residual and norm, PyTorch": lambda: reference.residual_rmsnorm(x, y, scale),
        "residual and norm, K1": lambda: rmsnorm.residual_rmsnorm(x, y, scale),
        "gate, PyTorch": lambda: reference.swiglu_gate(gate, up),
        "gate, K3": lambda: swiglu.swiglu_gate(gate, up),
    }
    return {name: launch_cost(run) for name, run in runs.items()}


def main() -> None:
    import torch
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from hotpath.measure.timing import CudaClock, measure

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    ids = AutoTokenizer.from_pretrained(args.model, local_files_only=True)(TEXT)["input_ids"]
    ids = (ids * ((DECODE_START + DECODE_STEPS) // len(ids) + 1))[: DECODE_START + DECODE_STEPS]
    tokens = torch.tensor([ids], device="cuda")
    original = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, local_files_only=True)
    original = original.cuda().eval()

    def writing(model: Any) -> Callable[[], None]:
        cache = DynamicCache(config=model.config)
        model(tokens[:, :DECODE_START], past_key_values=cache, use_cache=True, logits_to_keep=1)

        def run() -> None:
            for token in tokens[0, DECODE_START:]:
                model(token.view(1, 1), past_key_values=cache, use_cache=True)
            cache.crop(-DECODE_STEPS)  # negative: how many tokens to take off the end

        return run

    with torch.inference_mode():
        runs = {
            "original": writing(original),
            "fused": writing(fuse(share_weights(original))),
            "w4": writing(fuse(use_w4(share_weights(original), simulated=False))),
        }
        times = measure(runs, CudaClock(), rounds=ROUNDS)
        launching: dict[str, list[float]] = {name: [] for name in runs}
        work: dict[str, list[dict[str, Any]]] = {name: [] for name in runs}
        order = np.random.default_rng(0)
        clocks: dict[str, list[dict[str, float]]] = {name: [] for name in runs}
        for _ in range(ROUNDS):
            for i in order.permutation(len(runs)):
                name = list(runs)[i]
                torch.cuda.synchronize()
                start = time.perf_counter()
                runs[name]()
                launching[name].append((time.perf_counter() - start) / DECODE_STEPS * 1000)
                torch.cuda.synchronize()
        for _ in range(3):
            for i in order.permutation(len(runs)):
                name = list(runs)[i]
                clocks[name].append(clock_and_power(runs[name]))
        costs = launch_costs()
        for _ in range(PROFILED):
            for i in order.permutation(len(runs)):
                name = list(runs)[i]
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    runs[name]()
                    torch.cuda.synchronize()
                gpu = [e for e in prof.events() if str(e.device_type).endswith("CUDA")]
                work[name].append(gpu_work([(e.name, e.time_range.elapsed_us()) for e in gpu], DECODE_STEPS))
        found = {}
        for name in runs:
            middle = {k: float(np.median([w[k] for w in work[name]])) for k in work[name][0] if k != "largest"}
            found[name] = {
                "ms_per_token": float(np.median(times[name])) / DECODE_STEPS * 1000,
                "launching_ms_per_token": float(np.median(launching[name])),
                **{k: float(np.median([c[k] for c in clocks[name]])) for k in ("clock_mhz", "power_w")},
                **middle,
                "profiles": work[name],
            }
            print(name, json.dumps({k: v for k, v in found[name].items() if k != "profiles"}, indent=1), flush=True)
        print(json.dumps(costs, indent=1), flush=True)
    report = {"manifest": manifest.collect(), "writing": found, "launch_us": costs, "seconds": times}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
