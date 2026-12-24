"""Run the GPU correctness tests and save the outcome with a manifest.

    python -m hotpath.gputests --tests tests/test_kernels_gpu.py --out results/kernels --name correctness_t4

Also tries Nsight Compute on one kernel, because cloud machines often block the GPU counters it needs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from hotpath.measure import manifest

NCU_TARGET = """
import torch
from hotpath.kernels.swiglu import swiglu_gate
x = torch.randn(1 << 20, device="cuda", dtype=torch.float16)
swiglu_gate(x, x)
torch.cuda.synchronize()
"""


def run_tests(path: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "junit.xml"
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", str(path)]
        done = subprocess.run(command, capture_output=True, text=True)
        print(done.stdout[-6000:], done.stderr[-2000:], flush=True)
        if not report.exists():
            return {"ok": False, "error": (done.stdout + done.stderr)[-2000:]}
        suites = ET.parse(report).getroot().iter("testsuite")
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        for suite in suites:
            for key in counts:
                counts[key] += int(suite.get(key, 0))
        cases = ET.parse(report).getroot().iter("testcase")
        failed = [c.get("name") for c in cases if c.find("failure") is not None or c.find("error") is not None]
    # skipped tests must not pass for success: a missing GPU skips everything
    ran = counts["tests"] - counts["skipped"]
    return {"ok": done.returncode == 0 and ran > 0 and counts["skipped"] == 0, **counts, "failed": failed}


def try_ncu() -> dict[str, Any]:
    command = ["ncu", "--section", "SpeedOfLight", sys.executable, "-c", NCU_TARGET]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    text = done.stdout + done.stderr
    return {"ok": done.returncode == 0 and "SM Active Cycles" in text, "code": done.returncode, "output": text[-3000:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    report = {"manifest": manifest.collect(), "tests": run_tests(args.tests), "nsight_compute": try_ncu()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "manifest"}, indent=1))
    sys.exit(0 if report["tests"]["ok"] else 1)


if __name__ == "__main__":
    main()
