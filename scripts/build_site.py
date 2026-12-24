"""Collect the measured numbers the site shows from results/ into site/data.json.

    python scripts/build_site.py

The site never contains a measured number that is typed by hand. A result that doesn't exist yet is null, and the
page says that it hasn't been measured.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SETUPS = {"torch216": "Triton 3.9.0", "system": "Triton 3.6.0", "torch26": "Triton 3.2.0"}


def load(path: str) -> dict[str, Any] | None:
    file = ROOT / "results" / path
    if not file.exists():
        return None
    data: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    return data


def probe() -> dict[str, Any] | None:
    main = load("probe/kaggle_t4_torch216.json")
    if main is None:
        return None
    formats = {}
    for name, label in SETUPS.items():
        report = load(f"probe/kaggle_t4_{name}.json")
        if report:
            formats[label] = {k: v["ok"] for k, v in report["checks"]["triton"]["dtypes"].items()}
    checks = main["checks"]
    return {
        "source": "results/probe/kaggle_t4_torch216.json",
        "gpu": main["manifest"]["gpus"][0]["name"],
        "gb_per_s": checks["bandwidth"]["gb_per_s_median"],
        "same_code": checks["same_code"]["ratios"],
        "false_alarms": checks["same_code"]["false_alarms"],
        "formats": formats,
    }


def speed() -> dict[str, Any] | None:
    report = load("kernels/speed_t4.json")
    if report is None:
        return None
    rows = [{k: v for k, v in r.items() if k != "seconds"} for r in report["results"]]
    return {"source": "results/kernels/speed_t4.json", "rows": rows}


def model() -> dict[str, Any] | None:
    report = load("kernels/model_t4.json")
    if report is None:
        return None
    outputs = [r["outputs"] for r in report["repeats"]]
    return {"source": "results/kernels/model_t4.json", "summary": report["summary"], "outputs": outputs}


def main() -> None:
    data = {"probe": probe(), "speed": speed(), "model": model(), "tuner": None, "serving": None}
    (ROOT / "site/data.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    print({name: value is not None for name, value in data.items()})


if __name__ == "__main__":
    main()
