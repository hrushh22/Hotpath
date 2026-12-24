"""Everything the site and the README show, taken from results/.

    python -m hotpath.publish site             # writes site/data.json
    python -m hotpath.publish readme           # rewrites the results block in README.md
    python -m hotpath.publish readme --check   # fails if that block is out of date

No measured number is typed by hand. A result that doesn't exist yet is null, and the site and README say so.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hotpath.kernels.bench import BASELINES, MARGIN, verdict
from hotpath.measure.stats import MIN_ROUNDS, Ratio, speedup
from hotpath.serving import report as serving_report

START, END = "<!-- results: written by `python -m hotpath.publish readme` -->", "<!-- end of results -->"
PROBES = {"torch216": "Triton 3.9.0", "system": "Triton 3.6.0", "torch26": "Triton 3.2.0"}
SERVING_METRICS = {
    "throughput": (serving_report.throughput, 1.0),
    "ttft_p50": (serving_report.percentile("ttft_s", 50), 1000.0),
    "ttft_p95": (serving_report.percentile("ttft_s", 95), 1000.0),
    "latency_p50": (serving_report.percentile("latency_s", 50), 1.0),
    "latency_p95": (serving_report.percentile("latency_s", 95), 1.0),
}
KERNEL_NAMES = {
    "K1": "residual add and RMSNorm in one kernel",
    "K2": "multiply by 4-bit weights",
    "K3": "SwiGLU gate in one kernel",
}
BASELINE_NAMES = {
    "compile": "`torch.compile`",
    "eager": "PyTorch",
    "bitsandbytes": "bitsandbytes",
    "fp16": "fp16 weights",
    "unpack": "unpacking first",
}


def load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def probe(results: Path) -> dict[str, Any] | None:
    main = load(results / "probe/kaggle_t4_torch216.json")
    if main is None:
        return None
    formats = {}
    for name, label in PROBES.items():
        if other := load(results / f"probe/kaggle_t4_{name}.json"):
            formats[label] = {k: v["ok"] for k, v in other["checks"]["triton"]["dtypes"].items()}
    checks = main["checks"]
    return {
        "gpu": main["manifest"]["gpus"][0]["name"],
        "gb_per_s": checks["bandwidth"]["gb_per_s_median"],
        "same_code": checks["same_code"]["ratios"],
        "false_alarms": checks["same_code"]["false_alarms"],
        "formats": formats,
    }


def bytes_moved(kernel: str, rows: int, width: int) -> float:
    """What our kernel has to read and write at least once, in fp16. The denominator for "share of the memory limit"."""
    if kernel == "K1":
        return rows * width * (4 + 4) + 2 * width
    if kernel == "K3":
        return rows * width * (4 + 2)
    if kernel == "K2":
        from hotpath.kernels.bench import W4_OUT

        return width * W4_OUT * (0.5 + 2 / 128) + 2 * rows * (width + W4_OUT)
    raise ValueError(f"unknown kernel {kernel}")


def speed(results: Path) -> dict[str, Any] | None:
    rows, sources = [], []
    for name in ("speed_t4", "w4_speed_t4"):
        report = load(results / f"kernels/{name}.json")
        if report is None:
            continue
        sources.append(f"results/kernels/{name}.json")
        for case in report["results"]:
            seconds = {n: float(np.median([np.median(r[n]) for r in case["seconds"]])) for n in case["seconds"][0]}
            moved = bytes_moved(case["kernel"], case["rows"], case["width"])
            keep = {k: v for k, v in case.items() if k not in ("seconds", "launches")}
            counts = {n: len(names) for n, names in case["launches"].items()}
            keep |= {"microseconds": {n: s * 1e6 for n, s in seconds.items()}, "launches": counts}
            rows.append({**keep, "gb_per_s": moved / seconds["hotpath"] / 1e9})
    return {"sources": sources, "rows": rows} if rows else None


def model(results: Path) -> dict[str, Any] | None:
    report = load(results / "kernels/model_t4.json")
    if report is None:
        return None
    outputs = [r["outputs"] for r in report["repeats"]]
    return {"sources": ["results/kernels/model_t4.json"], "summary": report["summary"], "outputs": outputs}


def _best_per_build(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The fastest settings of every build in the full search. Descriptive: these are search rounds, not fresh ones."""
    mix = report["workload"]
    times: dict[str, list[float]] = {}
    configs: dict[str, Any] = {}
    for sample in report["samples"]:
        if sample["phase"] != "full" or "error" in sample:
            continue
        key = json.dumps(sample["config"], sort_keys=True)
        configs[key] = sample["config"]
        seconds = sample["prompt_s"] * mix["mix_prompt"] / mix["test_prompt"]
        times.setdefault(key, []).append(seconds + sample["gen_s"] * mix["mix_gen"] / mix["test_gen"])
    best: dict[str, dict[str, Any]] = {}
    for key, values in times.items():
        entry = {"config": configs[key], "seconds": float(np.median(values))}
        variant = configs[key]["variant"]
        if variant not in best or entry["seconds"] < best[variant]["seconds"]:
            best[variant] = entry
    return sorted(best.values(), key=lambda e: float(e["seconds"]))


def _weaker_builds(path: Path) -> list[dict[str, Any]]:
    """Builds with fewer CPU features against llama.cpp's portable default. Descriptive."""
    report = load(path)
    if report is None:
        return []
    times: dict[tuple[str, str], list[float]] = {}
    for sample in report["samples"]:
        if "error" not in sample:
            key = (sample["config"]["model"], sample["config"]["variant"])
            times.setdefault(key, []).append(sample["prompt_s"] + sample["gen_s"])
    found = []
    for (name, variant), seconds in times.items():
        base = times.get((name, "avx2"), [])
        if variant != "avx2" and len(base) == len(seconds) >= MIN_ROUNDS:
            r = speedup(seconds, base)
            found.append({"model": name, "variant": variant, "slower": r.speedup, "low": r.low, "high": r.high})
    return sorted(found, key=lambda f: (f["model"], float(f["slower"])))


def tuner(results: Path) -> dict[str, Any] | None:
    machines, sources = [], []
    for path in sorted((results / "tuner").glob("*.json")):
        report = load(path)
        if not report or not report.get("models_done"):
            continue  # a trial run, or a search that didn't finish a model
        machine = report["machine"]
        gpu = machine["gpus"][0]["name"] if machine["gpus"] else None
        found = []
        for name, done in report["models_done"].items():
            keys = ("winner", "winner_seconds", "baseline", "against_baseline", "against_baseline_same_settings")
            kept = {k: done.get(k) for k in (*keys, "tied", "search_comparison", "workload", "configurations")}
            ratio = done.get("against_baseline")
            kept["verdict"] = verdict([_ratio(ratio)]) if ratio else "no result"
            found.append({"model": name, **kept, "problems": done["problems"], "builds": _best_per_build(done)})
        sources.append(f"results/tuner/{path.name}")
        weaker = path.with_name(f"{path.stem}_reference.json")
        if weaker.exists():
            sources.append(f"results/tuner/{weaker.name}")
        # two sessions can get the same CPU, so the file name keeps them apart
        name = gpu or f"{machine['cpu_model']}, session {path.stem[-1]}"
        machines.append({"name": name, "gpu": bool(gpu), "models": found, "weaker": _weaker_builds(weaker)})
    return {"sources": sources, "machines": machines} if machines else None


def _ratio(data: Mapping[str, Any]) -> Ratio:
    return Ratio(data["speedup"], data["low"], data["high"], data["rounds"])


def serving(results: Path) -> dict[str, Any] | None:
    runs: dict[tuple[str, str, int], dict[str, Any]] = {}
    sources = []
    for path in sorted((results / "serving").glob("*_pass[12].json")):
        report = load(path)
        if not report or not report["complete"]:
            continue
        runs[report["server"]["name"], report["server"]["format"], int(path.stem[-1])] = report
        sources.append(f"results/serving/{path.name}")
    if not runs:
        return None
    shown = []
    for (server, weights, number), report in runs.items():
        levels: dict[str, Any] = {}
        for level, rounds in report["levels"].items():
            requests = [r["ok"] for x in rounds for r in x["requests"]]
            levels[level] = {"failed": requests.count(False), "requests": len(requests)}
            for metric, (statistic, scale) in SERVING_METRICS.items():
                values = serving_report.bootstrap(rounds, statistic)
                clean = [None if v is None or not np.isfinite(v) else v * scale for v in values]
                levels[level][metric] = clean
        shown.append({"server": server, "format": weights, "pass": number, "levels": levels})
    return {"sources": sources, "runs": shown, "primary": serving_primary(runs)}


def serving_primary(runs: Mapping[tuple[str, str, int], dict[str, Any]]) -> dict[str, Any] | None:
    """vLLM over llama.cpp at fp16 with 16 requests at a time. Needs both passes of both servers."""
    ratios = []
    for number in (1, 2):
        pair = [runs.get((server, "fp16", number)) for server in ("vllm", "llama.cpp")]
        if pair[0] is None or pair[1] is None:
            return None
        ours, base = (report["levels"]["16"] for report in (pair[0], pair[1]))
        if min(len(ours), len(base)) < MIN_ROUNDS:
            return None
        try:
            ratios.append(serving_report.throughput_ratio(ours, base))
        except ValueError as exc:
            return {"verdict": f"no result: {exc}", "repeats": []}
    repeats = [{"speedup": r.speedup, "low": r.low, "high": r.high} for r in ratios]
    return {"verdict": verdict(ratios), "repeats": repeats}


def collect(results: Path) -> dict[str, Any]:
    parts = {"probe": probe, "speed": speed, "model": model, "tuner": tuner, "serving": serving}
    return {name: part(results) for name, part in parts.items()}


def _spread(repeats: Sequence[Mapping[str, float]]) -> str:
    """Every repeat's speedup, and the outer ends of their intervals."""
    if not repeats:
        return "-"
    values = ", ".join(f"{r['speedup']:.2f}x" for r in repeats)
    return f"{values} [{min(r['low'] for r in repeats):.2f}, {max(r['high'] for r in repeats):.2f}]"


def _kernel_lines(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, str, str]]:
    lines = []
    for row in rows:
        if row["primary"]:
            baseline = BASELINES[row["kernel"]][0]
            outcome = row[f"vs_{baseline}"]
            question = f"{row['kernel']} ({KERNEL_NAMES[row['kernel']]}) against {BASELINE_NAMES[baseline]}"
            lines.append((question, outcome["verdict"], _spread(outcome["repeats"])))
    return lines


def readme_block(data: Mapping[str, Any]) -> str:
    """The pre-registered primary comparisons, and nothing else."""
    lines: list[tuple[str, str, str]] = []
    missing = []
    if data["speed"]:
        lines += _kernel_lines(data["speed"]["rows"])
    else:
        missing.append("kernel speed")
    if data["model"]:
        for variant in ("fused", "w4"):
            outcome = data["model"]["summary"][f"{variant}, generate"]
            kernels = "K1 and K3" if variant == "fused" else "all three kernels"
            question = f"Qwen3-1.7B writing text with {kernels}, against the original"
            lines.append((question, outcome["verdict"], _spread(outcome["repeats"])))
    else:
        missing.append("speed inside Qwen3-1.7B")
    if data["tuner"]:
        for machine in data["tuner"]["machines"]:
            for found in machine["models"]:
                ratio, name = found["against_baseline"], f"{found['model']} on {machine['name']}"
                spread = _spread([ratio]) if ratio else "; ".join(found["problems"])
                question = f"Best llama.cpp setup against the default, {name}"
                if found["winner"] and found["winner"]["variant"] == found["baseline"]["variant"]:
                    question += " (same build, so the settings alone)"
                lines.append((question, found["verdict"], spread))
                gap = (found["search_comparison"] or {}).get("gap")
                if gap:
                    near = "near-best" if gap["high"] < 1.05 else "not shown to be near-best"
                    text = f"full search's pick is {gap['full_pick_speedup_over_halving_pick']:.2f}x"
                    text += f" [{gap['low']:.2f}, {gap['high']:.2f}]"
                    if found["search_comparison"]["same_pick"]:
                        text = "both picked the same setup"
                    lines.append((f"Quick search against full search, {name}", near, text))
    else:
        missing.append("tuned against default llama.cpp")
    if data["serving"] and data["serving"]["primary"]:
        outcome = data["serving"]["primary"]
        question = "vLLM against llama.cpp server, fp16, 16 requests at a time"
        lines.append((question, outcome["verdict"], _spread(outcome["repeats"])))
    else:
        missing.append("serving comparison")
    out: list[str] = []
    if lines:
        out += ["| Comparison | Result | Speedup in each run [widest 95% interval] |", "|---|---|---|"]
        out += [f"| {question} | **{result}** | {spread} |" for question, result, spread in lines]
        margin = f"{MARGIN:.0%}"
        out += ["", f"Above 1x means faster. A result only counts as a difference beyond {margin}, in every run."]
    if missing:
        if out:
            out.append("")
        out.append(f"Not measured yet: {', '.join(missing)}.")
    return "\n".join([START, "", *out, "", END])


def update_readme(text: str, block: str) -> str:
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("README.md needs exactly one results block")
    before, rest = text.split(START)
    return before + block + rest.split(END)[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=["site", "readme"])
    ap.add_argument("--root", type=Path, default=Path())
    ap.add_argument("--check", action="store_true", help="only say whether README.md is up to date")
    args = ap.parse_args()
    data = collect(args.root / "results")
    if args.target == "site":
        (args.root / "site/data.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
        print({name: value is not None for name, value in data.items()})
        return
    path = args.root / "README.md"
    old = path.read_text(encoding="utf-8")
    new = update_readme(old, readme_block(data))
    if args.check and new != old:
        sys.exit("README.md does not match results/: run `python -m hotpath.publish readme`")
    if not args.check:
        path.write_text(new, encoding="utf-8")
    print("README.md is up to date")


if __name__ == "__main__":
    main()
