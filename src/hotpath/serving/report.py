"""Turn raw result files into a markdown table.

The unit of repetition is the round. Percentiles pool the requests of all rounds, and the 95% interval comes from
resampling whole rounds, because requests that ran together are not independent.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from hotpath.measure.stats import MIN_ROUNDS, Ratio

Round = dict[str, Any]

MIXED_NOTE = (
    "At fp16 both servers run the same weights in the same precision. The quantized rows use each server's own format, "
    "so a difference there mixes the server and the format and is not a server difference alone."
)
FORMATS = {
    ("llama.cpp", "fp16"): "fp16 (GGUF F16)",
    ("llama.cpp", "q4"): "4-bit (GGUF Q4_K_M)",
    ("llama.cpp", "q8"): "8-bit (GGUF Q8_0)",
    ("vllm", "fp16"): "fp16",
    ("vllm", "q4"): "4-bit (bitsandbytes)",
    ("vllm", "q8"): "8-bit (GPTQ)",
}


def bootstrap(
    rounds: Sequence[Round], statistic: Callable[[Sequence[Round]], float], *, resamples: int = 2000, seed: int = 0
) -> tuple[float, float | None, float | None]:
    """The statistic and its 95% interval. No interval with fewer than MIN_ROUNDS rounds."""
    value = statistic(rounds)
    if len(rounds) < MIN_ROUNDS:
        return value, None, None
    picks = np.random.default_rng(seed).integers(0, len(rounds), size=(resamples, len(rounds)))
    draws = np.array([statistic([rounds[i] for i in row]) for row in picks])
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:  # every request failed
        return value, None, None
    low, high = np.quantile(draws, [0.025, 0.975])
    return value, float(low), float(high)


def throughput(rounds: Sequence[Round]) -> float:
    """Median over rounds of output tokens per second from successful requests."""
    rates = [sum(r["output_tokens"] for r in x["requests"] if r["ok"]) / x["wall_s"] for x in rounds]
    return float(np.median(rates))


def throughput_ratio(contender: Sequence[Round], base: Sequence[Round], *, seed: int = 0) -> Ratio:
    """How many times the base server's throughput the contender reaches. Above 1 means the contender is faster.

    The two servers ran at different times, so their rounds are not pairs and are resampled separately.
    """
    if min(len(contender), len(base)) < MIN_ROUNDS:
        raise ValueError(f"need at least {MIN_ROUNDS} rounds of each server")
    rng = np.random.default_rng(seed)
    rates = [np.array([throughput([x]) for x in rounds]) for rounds in (contender, base)]
    if min(r.min() for r in rates) <= 0:
        raise ValueError("a round without a successful request has no usable throughput")
    draws = [np.median(r[rng.integers(0, len(r), size=(5000, len(r)))], axis=1) for r in rates]
    low, high = np.quantile(draws[0] / draws[1], [0.025, 0.975])
    ratio = float(np.median(rates[0]) / np.median(rates[1]))
    return Ratio(ratio, float(low), float(high), min(len(contender), len(base)))


def percentile(metric: str, q: float) -> Callable[[Sequence[Round]], float]:
    def statistic(rounds: Sequence[Round]) -> float:
        values = [r[metric] for x in rounds for r in x["requests"] if r["ok"] and r[metric] is not None]
        return float(np.percentile(values, q)) if values else float("nan")

    return statistic


def _cell(rounds: Sequence[Round], statistic: Callable[[Sequence[Round]], float], scale: float) -> str:
    value, low, high = bootstrap(rounds, statistic)
    if not np.isfinite(value):
        return "-"
    digits = 1 if abs(value * scale) < 100 else 0
    text = f"{value * scale:.{digits}f}"
    if low is not None and high is not None:
        text += f" [{low * scale:.{digits}f}, {high * scale:.{digits}f}]"
    return text


COLUMNS: tuple[tuple[str, Callable[[Sequence[Round]], float], float], ...] = (
    ("Output tok/s", throughput, 1),
    ("TTFT p50 ms", percentile("ttft_s", 50), 1000),
    ("TTFT p95 ms", percentile("ttft_s", 95), 1000),
    ("Per token p50 ms", percentile("tpot_s", 50), 1000),
    ("Per token p95 ms", percentile("tpot_s", 95), 1000),
    ("Latency p50 s", percentile("latency_s", 50), 1),
    ("Latency p95 s", percentile("latency_s", 95), 1),
)


def summary(reports: Sequence[dict[str, Any]]) -> str:
    """One row per result file and concurrency level. Files are never pooled."""
    if not reports:
        raise ValueError("no result files")
    shapes = {(r["workload"]["prompt_tokens"], r["workload"]["output_tokens"]) for r in reports}
    if len({repr(sorted(r["workload"].items())) for r in reports}) > 1:
        raise ValueError("result files used different workloads, so they cannot share a table")
    prompt, output = shapes.pop()
    header = ["Server", "Weights", "Concurrency", "Rounds", "Failed", *(name for name, _, _ in COLUMNS)]
    rows = [header, ["---"] * len(header)]
    notes: list[str] = []
    for report in reports:
        server = report["server"]
        name, weights = server["name"], FORMATS.get((server["name"], server["format"]), server["format"])
        label = f"{name}, {weights}"
        if not report["complete"]:
            notes.append(f"{label}: the run did not finish.")
        for level, rounds in sorted(report["levels"].items(), key=lambda item: int(item[0])):
            requests = [r for x in rounds for r in x["requests"]]
            failed = [r for r in requests if not r["ok"]]
            cells = [_cell(rounds, statistic, scale) if rounds else "-" for _, statistic, scale in COLUMNS]
            rows.append([name, weights, level, str(len(rounds)), f"{len(failed)}/{len(requests)}", *cells])
            for error, count in Counter(r["error"] for r in failed).most_common(3):
                text = " ".join(str(error).split())[:200]
                notes.append(f"{label}, concurrency {level}: {count} failed with `{text}`")
        if any(r["cached_tokens"] for rounds in report["levels"].values() for x in rounds for r in x["requests"]):
            notes.append(f"{label}: the server reported cached prompt tokens, so caching was not fully off.")
    gpus = {tuple(g["name"] for g in r["manifest"]["gpus"]) for r in reports}
    if len(gpus) > 1:
        notes.append("The result files come from different GPU setups, so their rows are not comparable.")
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines += [
        "",
        f"Every request: {prompt} prompt tokens and {output} output tokens, greedy, end-of-text ignored. "
        "Closed loop. Square brackets are 95% bootstrap intervals over rounds. "
        "Latency figures use successful requests only.",
        "",
        MIXED_NOTE,
    ]
    if notes:
        lines += ["", *(f"- {note}" for note in notes)]
    return "\n".join(lines) + "\n"
