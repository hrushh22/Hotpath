"""Find the fastest configuration for a workload, then measure how much faster it really is.

The workload is a number of prompt tokens and a number of generated tokens. Each sample gives a predicted total
time for that mix, assuming time grows in proportion to token count from the measured test sizes.

The winner is picked on the search rounds. Its speedup is then measured on new rounds, because the best of many
noisy results looks better than it is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from hotpath.measure.stats import MIN_ROUNDS, speedup
from hotpath.tuner.bench import Config, Sample, Session


@dataclass(frozen=True)
class Workload:
    mix_prompt: int = 512
    mix_gen: int = 128
    test_prompt: int = 512  # sizes llama-bench actually ran
    test_gen: int = 128

    def __post_init__(self) -> None:
        if min(self.mix_prompt, self.mix_gen) < 0 or self.mix_prompt + self.mix_gen == 0:
            raise ValueError("the workload needs some tokens")
        if min(self.test_prompt, self.test_gen) <= 0:
            raise ValueError("test sizes must be positive")

    def seconds(self, sample: Sample) -> float:
        return sample.prompt_s * self.mix_prompt / self.test_prompt + sample.gen_s * self.mix_gen / self.test_gen


@dataclass
class Found:
    """Outcome of a search. `ranked` holds the survivors, fastest first."""

    mode: str
    ranked: list[Config]
    scores: dict[Config, float] = field(default_factory=dict)
    runs: int = 0
    seconds: float = 0.0


class _Trial:
    def __init__(self, session: Session, workload: Workload, phase: str) -> None:
        self.session, self.workload, self.phase = session, workload, phase
        self.times: dict[Config, list[float]] = {}
        self.runs = 0
        self.seconds = 0.0

    def round(self, configs: Sequence[Config]) -> None:
        before = len(self.session.records)
        for config, sample in self.session.round(configs, self.phase).items():
            self.times.setdefault(config, []).append(self.workload.seconds(sample))
            self.seconds += sample.wall_s
        self.runs += len(self.session.records) - before

    def rank(self, configs: Sequence[Config]) -> list[Config]:
        alive = [c for c in configs if c not in self.session.failed]
        return sorted(alive, key=lambda c: (float(np.median(self.times[c])), c))

    def result(self, ranked: list[Config]) -> Found:
        scores = {c: float(np.median(self.times[c])) for c in ranked}
        return Found(self.phase, ranked, scores, self.runs, self.seconds)


def halving(
    session: Session,
    configs: Sequence[Config],
    workload: Workload,
    *,
    first_rounds: int = 2,
    final_rounds: int = 8,
    eta: int = 3,
    finalists: int = 4,
) -> Found:
    """Successive halving: keep the best 1/eta, give the survivors twice the rounds, repeat."""
    if not configs or first_rounds < 1 or eta < 2 or finalists < 1:
        raise ValueError("nothing to search, or bad search settings")
    trial = _Trial(session, workload, "halving")
    alive, done, target = list(configs), 0, first_rounds
    while True:
        while done < target:
            trial.round(alive)
            done += 1
        ranked = trial.rank(alive)
        if len(ranked) <= finalists:
            break
        alive = ranked[: max(finalists, math.ceil(len(ranked) / eta))]
        target *= 2
    while done < final_rounds and ranked:
        trial.round(ranked)
        done += 1
        ranked = trial.rank(ranked)
    return trial.result(ranked)


def full(
    session: Session, configs: Sequence[Config], workload: Workload, *, rounds: int = 10, finalists: int = 4
) -> Found:
    """Every configuration gets every round. The reference that halving is judged against."""
    if not configs or rounds < 1 or finalists < 1:
        raise ValueError("nothing to search, or bad search settings")
    trial = _Trial(session, workload, "full")
    for _ in range(rounds):
        trial.round(configs)
    return trial.result(trial.rank(configs)[:finalists])


def _ratio(base: list[float], other: list[float], seed: int) -> dict[str, Any]:
    r = speedup(base, other, seed=seed)
    return {"speedup": r.speedup, "low": r.low, "high": r.high, "rounds": r.rounds, "verdict": r.verdict}


def confirm(
    session: Session,
    workload: Workload,
    searches: Sequence[Found],
    baseline: Config,
    *,
    rounds: int = 20,
) -> dict[str, Any]:
    """New rounds for each search's winner, its finalists and the baseline."""
    if rounds < MIN_ROUNDS:
        raise ValueError(f"confirmation needs at least {MIN_ROUNDS} rounds")
    report: dict[str, Any] = {"baseline": asdict(baseline), "winner": None, "problems": []}
    searched = [s for s in searches if s.ranked]
    if not searched:
        report["problems"].append("every configuration failed")
        return report
    winner = searched[0].ranked[0]
    same_settings = Config(**{**asdict(winner), "variant": baseline.variant, "gpu_layers": baseline.gpu_layers})
    wanted = [c for s in searched for c in s.ranked] + [baseline, same_settings]
    contenders = list(dict.fromkeys(wanted))
    session.failed.clear()
    trial = _Trial(session, workload, "confirm")
    for _ in range(rounds):
        trial.round(contenders)

    def times(config: Config) -> list[float] | None:
        return None if config in session.failed else trial.times[config]

    best = times(winner)
    if best is None:
        report["problems"].append(f"the winner failed during confirmation: {session.failed[winner]}")
        return report
    report["winner"] = asdict(winner)
    report["winner_seconds"] = float(np.median(best))
    for key, config in (("against_baseline", baseline), ("against_baseline_same_settings", same_settings)):
        base = times(config)
        if base is None:
            report[key] = None
            report["problems"].append(f"{config.label} failed: {session.failed[config]}")
        else:
            report[key] = _ratio(base, best, session.seed)
    # "faster" here means the other configuration beat the chosen winner on the new rounds
    others = []
    for config in dict.fromkeys(c for s in searched for c in s.ranked):
        other = times(config)
        if config != winner and other is not None:
            others.append({"config": asdict(config), **_ratio(best, other, session.seed)})
    report["tied"] = [o["config"] for o in others if o["verdict"] == "no clear difference"]
    report["finalists"] = others
    if len(searched) > 1:
        report["search_comparison"] = _compare(searched[0], searched[1], times)
    return report


def _compare(quick: Found, reference: Found, times: Any) -> dict[str, Any]:
    """How far the quick search's pick is from the full search's pick, and what it saved."""
    a, b = times(quick.ranked[0]), times(reference.ranked[0])
    gap = None
    if a is not None and b is not None:
        ratio = speedup(a, b)
        gap = {"full_pick_speedup_over_halving_pick": ratio.speedup, "low": ratio.low, "high": ratio.high}
    return {
        "same_pick": quick.ranked[0] == reference.ranked[0],
        "gap": gap,
        "halving": {"runs": quick.runs, "seconds": quick.seconds},
        "full": {"runs": reference.runs, "seconds": reference.seconds},
        "seconds_saved": reference.seconds - quick.seconds,
    }


def summary(found: Found) -> dict[str, Any]:
    return {
        "mode": found.mode,
        "runs": found.runs,
        "seconds": found.seconds,
        "ranked": [{"config": asdict(c), "median_seconds": found.scores[c]} for c in found.ranked],
    }


def recommend(
    session: Session,
    configs: Sequence[Config],
    baseline: Config,
    workload: Workload,
    *,
    mode: str = "halving",
    finalists: int = 4,
    full_rounds: int = 10,
    confirm_rounds: int = 20,
) -> dict[str, Any]:
    """One model's recommendation. Mode "both" runs both searches so they can be compared."""
    if mode not in ("halving", "full", "both"):
        raise ValueError(f"unknown mode {mode}")
    searches = []
    if mode in ("halving", "both"):
        searches.append(halving(session, configs, workload, finalists=finalists))
    if mode in ("full", "both"):
        session.failed.clear()  # both searches must pay for the same failures
        searches.append(full(session, configs, workload, rounds=full_rounds, finalists=finalists))
    report = confirm(session, workload, searches, baseline, rounds=confirm_rounds)
    report["workload"] = asdict(workload)
    report["configurations"] = len(configs)
    report["searches"] = [summary(s) for s in searches]
    return report
