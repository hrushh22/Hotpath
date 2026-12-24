"""The requests every server gets.

Prompts are random token ids, not text: both servers accept them, so the prompt length is exactly what we ask for and
does not depend on a tokenizer. Every request has its own prompt, so no server can reuse an earlier one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Qwen3 puts its special tokens at 151643 and above; the very low ids are single characters and control bytes.
TOKEN_RANGE = (1000, 150_000)


@dataclass(frozen=True)
class Workload:
    prompt_tokens: int = 512
    output_tokens: int = 128
    rounds: int = 10
    levels: tuple[int, ...] = (1, 4, 16)
    # requests per round at each level: several full waves, so one slow request does not decide the round
    requests: tuple[int, ...] = (16, 16, 64)
    seed: int = 0

    def __post_init__(self) -> None:
        if len(self.levels) != len(self.requests):
            raise ValueError("give one request count per concurrency level")
        if min(self.prompt_tokens, self.output_tokens, self.rounds, *self.levels, *self.requests) < 1:
            raise ValueError("lengths, rounds, levels and request counts must be positive")
        if len(set(self.levels)) != len(self.levels):
            raise ValueError("concurrency levels must differ")
        if any(n < c for c, n in zip(self.levels, self.requests, strict=True)):
            raise ValueError("each level needs at least as many requests as its concurrency")

    def prompts(self, level: int, round_index: int) -> list[list[int]]:
        """The prompts of one round. Round -1 is the warm-up."""
        count = self.requests[self.levels.index(level)]
        low, high = TOKEN_RANGE
        return [
            np.random.default_rng([self.seed, level, round_index + 1, i])
            .integers(low, high, size=self.prompt_tokens)
            .tolist()
            for i in range(count)
        ]
