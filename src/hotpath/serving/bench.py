"""One result file: every concurrency level of a workload against one running server."""

from __future__ import annotations

import hashlib
import json
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from hotpath.measure import manifest
from hotpath.serving import load
from hotpath.serving.servers import MODEL_NAME, Server
from hotpath.serving.workload import Workload

# not in the manifest's list, but they decide what the servers do
SERVER_PACKAGES = ("bitsandbytes", "vllm-bnb-plugin")


def _scrub(text: str) -> str:
    """Result files are public, so the home directory (and the user name in it) is replaced."""
    home = str(Path.home())
    return text.replace(home, "~") if len(home) > 1 else text


def _packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in SERVER_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def describe_model(path: Path) -> dict[str, Any]:
    """Enough to tell later exactly which weights were served."""
    files = [path] if path.is_file() else sorted(p for p in path.glob("*") if p.suffix in (".safetensors", ".gguf"))
    described = []
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as f:
            while block := f.read(1 << 20):
                digest.update(block)
        described.append({"name": file.name, "bytes": file.stat().st_size, "sha256": digest.hexdigest()})
    return {"files": described}


def bodies(workload: Workload, level: int, round_index: int, extra: dict[str, object]) -> list[dict[str, Any]]:
    return [
        {
            "model": MODEL_NAME,
            "prompt": prompt,
            "max_tokens": workload.output_tokens,
            "temperature": 0,
            "ignore_eos": True,  # every server must produce the same number of tokens
            "seed": workload.seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            **extra,
        }
        for prompt in workload.prompts(level, round_index)
    ]


def run(
    server: Server,
    workload: Workload,
    out: Path,
    *,
    weight_format: str,
    model: dict[str, Any] | None = None,
    request_timeout: float = 600,
) -> dict[str, Any]:
    """Warm up, then run the levels in a new random order every round. The file is rewritten after each step."""
    spec = server.spec
    report: dict[str, Any] = {
        "manifest": manifest.collect(seed=workload.seed),
        "server": {
            "name": spec.name,
            "format": weight_format,
            "version": server.version,
            "command": spec.command,
            "env": dict(spec.env),
            "extra_body": dict(spec.extra_body),
            "packages": _packages(),
            "startup_s": server.startup_s,
            "model": model,
        },
        "workload": {
            "prompt_tokens": workload.prompt_tokens,
            "output_tokens": workload.output_tokens,
            "rounds": workload.rounds,
            "levels": list(workload.levels),
            "requests": list(workload.requests),
            "seed": workload.seed,
        },
        "complete": False,
        "warmup": {},
        "levels": {str(level): [] for level in workload.levels},
    }

    def save() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_scrub(json.dumps(report, indent=1)) + "\n", encoding="utf-8")

    def one_round(level: int, index: int) -> dict[str, Any]:
        batch = bodies(workload, level, index, dict(spec.extra_body))
        done = load.run_round("127.0.0.1", spec.port, batch, level, timeout=request_timeout)
        failed = [r["error"] for r in done["requests"] if not r["ok"]]
        label = "warm-up" if index < 0 else f"round {index + 1}/{workload.rounds}"
        note = f", {len(failed)} failed: {failed[0]}" if failed else ""
        print(f"{spec.name} {label}, concurrency {level}: {done['wall_s']:.1f} s{note}", flush=True)
        return done

    for level in workload.levels:
        warm = report["warmup"][str(level)] = one_round(level, -1)
        save()
        if not any(r["ok"] for r in warm["requests"]):
            raise server.failure(f"failed every warm-up request, first error: {warm['requests'][0]['error']}")
    rng = np.random.default_rng(workload.seed)
    for index in range(workload.rounds):
        for i in rng.permutation(len(workload.levels)):
            level = workload.levels[i]
            report["levels"][str(level)].append(one_round(level, index))
            save()
            if not server.alive():
                report["server"]["log_tail"] = server.log_tail()
                save()
                raise server.failure("died during the run")
    report["complete"] = True
    save()
    return report
