"""Run llama-bench, one configuration at a time, in a new random order every round.

Output format: tools/llama-bench at the pinned commit, `-o json`. llama-bench exits with code 1 on a failed model
load or context, which can leave half a JSON array behind.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hotpath.tuner.variants import LLAMA_COMMIT

# Where threads and memory go on a machine with several CPUs. "any" leaves it to the operating system. These runs read
# the model into memory instead of mapping the file, because a mapped file stays where an earlier run put it.
PLACEMENTS: dict[str, tuple[str, ...]] = {
    "any": (),
    "one-cpu": ("numactl", "--cpunodebind=0", "--membind=0"),
    "interleave": ("numactl", "--interleave=all"),
}
OOM_SIGNS = ("out of memory", "failed to allocate", "unable to allocate", "bad_alloc", "cudamalloc failed")


@dataclass(frozen=True, order=True)
class Config:
    variant: str
    model: str  # file name only: full paths would put user names into public results
    batch: int = 2048
    ubatch: int = 512
    threads: int = 4
    flash_attn: str = "auto"
    gpu_layers: int = 0
    placement: str = ""  # a key of PLACEMENTS, or empty for a plain run

    @property
    def label(self) -> str:
        return (
            f"{self.variant} {self.model} b={self.batch} ub={self.ubatch} t={self.threads} "
            f"fa={self.flash_attn} ngl={self.gpu_layers}" + (f" on={self.placement}" if self.placement else "")
        )


@dataclass(frozen=True)
class Sample:
    """Seconds to read the test prompt and to generate the test tokens, once."""

    prompt_s: float
    gen_s: float
    wall_s: float  # whole process including model load: what the search costs


class BenchError(RuntimeError):
    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


Measure = Callable[[Config], Sample]


def make_configs(
    variants: Mapping[str, bool],
    model: str,
    *,
    batches: Sequence[int],
    ubatches: Sequence[int],
    threads: Sequence[int],
    flash_attn: Sequence[str],
    gpu_layers: Sequence[int],
    placements: Sequence[str] = ("",),
) -> list[Config]:
    """All combinations. `variants` maps each name to whether it uses CUDA."""
    found: dict[Config, None] = {}
    for variant, cuda in variants.items():
        layers = gpu_layers if cuda else (0,)
        for batch, ubatch, t, fa, ngl, place in itertools.product(
            batches, ubatches, threads, flash_attn, layers, placements
        ):
            if ubatch <= batch:  # llama.cpp would cut ubatch down to batch, giving a duplicate
                found[Config(variant, model, batch, ubatch, t, fa, ngl, place)] = None
    return list(found)


def parse_output(text: str, n_prompt: int, n_gen: int) -> tuple[float, float]:
    """Median seconds for the prompt test and the generation test."""
    try:
        rows = json.loads(text)
        seconds = {}
        for name, prompt, gen in (("prompt", n_prompt, 0), ("gen", 0, n_gen)):
            row = next(r for r in rows if r["n_prompt"] == prompt and r["n_gen"] == gen)
            commit = str(row.get("build_commit", ""))
            if commit not in ("", "unknown") and not LLAMA_COMMIT.startswith(commit):
                raise BenchError("wrong build", f"llama-bench reports commit {commit}")
            samples = np.asarray(row["samples_ns"], dtype=np.float64)
            if samples.size == 0 or not np.all(np.isfinite(samples)) or np.any(samples <= 0):
                raise BenchError("bad output", f"no usable {name} samples")
            seconds[name] = float(np.median(samples)) / 1e9
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, StopIteration) as exc:
        raise BenchError("bad output", f"{type(exc).__name__}: {exc}"[:300]) from exc
    return seconds["prompt"], seconds["gen"]


@dataclass
class LlamaBench:
    """Measure a configuration with the llama-bench binary of its variant."""

    binaries: Mapping[str, Path]
    models: Mapping[str, Path]
    n_prompt: int = 512
    n_gen: int = 128
    reps: int = 1
    timeout: float = 900

    def command(self, config: Config) -> list[str]:
        return [
            *(PLACEMENTS[config.placement] if config.placement else ()),
            str(self.binaries[config.variant]),
            *("-m", str(self.models[config.model])),
            *("-p", str(self.n_prompt), "-n", str(self.n_gen), "-r", str(self.reps)),
            *("-b", str(config.batch), "-ub", str(config.ubatch), "-t", str(config.threads)),
            *("-fa", config.flash_attn, "-ngl", str(config.gpu_layers), "-o", "json"),
            *(("-lm", "none") if config.placement else ()),
        ]

    def __call__(self, config: Config) -> Sample:
        # one GPU only: splitting across two is a different question
        env = {"CUDA_VISIBLE_DEVICES": "0", **os.environ}
        start = time.perf_counter()
        try:
            done = subprocess.run(
                self.command(config), capture_output=True, text=True, errors="replace", timeout=self.timeout, env=env
            )
        except subprocess.TimeoutExpired as exc:
            raise BenchError("timeout", f"no result after {self.timeout} s") from exc
        except OSError as exc:
            raise BenchError("crash", f"could not start llama-bench: {exc.strerror}") from exc
        wall = time.perf_counter() - start
        if done.returncode != 0:
            message = done.stderr.strip()
            # exit code -9 is how the Linux out-of-memory killer shows up
            oom = done.returncode == -9 or any(sign in message.lower() for sign in OOM_SIGNS)
            raise BenchError("out of memory" if oom else "crash", f"exit code {done.returncode}: {message[-500:]}")
        prompt_s, gen_s = parse_output(done.stdout, self.n_prompt, self.n_gen)
        return Sample(prompt_s, gen_s, wall)


class Session:
    """Keeps every raw sample and remembers which configurations failed."""

    def __init__(self, measure: Measure, seed: int = 0, save: Callable[[Session], None] | None = None) -> None:
        self.measure = measure
        self.seed = seed
        self.save = save
        self.records: list[dict[str, Any]] = []
        self.failed: dict[Config, str] = {}
        self.all_failures: dict[Config, str] = {}
        self._rng = np.random.default_rng(seed)
        self._rounds = 0

    def round(self, configs: Sequence[Config], phase: str) -> dict[Config, Sample]:
        """Run each configuration that has not failed once, in random order."""
        alive = [c for c in configs if c not in self.failed]
        results = {}
        for i in self._rng.permutation(len(alive)):
            config = alive[i]
            record: dict[str, Any] = {"phase": phase, "round": self._rounds, "config": asdict(config)}
            try:
                sample = self.measure(config)
            except BenchError as exc:
                self.failed[config] = self.all_failures[config] = str(exc)
                record["error"] = str(exc)
            else:
                results[config] = sample
                record.update(asdict(sample))
            self.records.append(record)
        self._rounds += 1
        if self.save:
            self.save(self)
        return results

    def failures(self) -> list[dict[str, Any]]:
        return [{"config": asdict(c), "reason": reason} for c, reason in self.all_failures.items()]
