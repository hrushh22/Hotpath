"""Choose K2's block sizes, on a matrix shape that the reported benchmark does not use.

python -m hotpath.kernels.tune --out results/kernels --name tuning_t4
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any

import numpy as np

from hotpath.measure import manifest

WIDTH, OUT = 1024, 3072  # half of Qwen3-1.7B's layer in both directions
ROW_BLOCKS = (4, 8, 16, 32, 64)
DOT_BLOCKS = ((16, 16), (16, 32), (32, 32), (32, 64), (64, 32), (64, 64))
DOT_ROWS = 256


def main() -> None:
    import torch

    from hotpath.kernels.w4 import linear, quantize
    from hotpath.measure.timing import CudaClock, measure

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    dense = torch.randn(OUT, WIDTH, device="cuda", generator=torch.Generator("cuda").manual_seed(0)) * 0.05
    weight, dense = quantize(dense), dense.half()
    report: dict[str, Any] = {"manifest": manifest.collect(), "width": WIDTH, "out": OUT, "medians_us": {}}
    for rows in (1, DOT_ROWS):
        x = torch.randn(rows, WIDTH, device="cuda", dtype=torch.float16)
        runs: dict[str, Any] = {"fp16 matrix": functools.partial(torch.nn.functional.linear, x, dense)}
        if rows == 1:
            runs |= {f"row {b}": functools.partial(linear, x, weight, "row", row_block=b) for b in ROW_BLOCKS}
        runs |= {
            f"block {r}x{c}": functools.partial(linear, x, weight, "block", block_rows=r, block_cols=c)
            for r, c in DOT_BLOCKS
        }
        with torch.inference_mode():
            times = measure(runs, CudaClock(), rounds=20)
        medians = {name: round(float(np.median(t)) * 1e6, 2) for name, t in times.items()}
        report["medians_us"][str(rows)] = medians
        print(rows, json.dumps(medians, indent=1), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
