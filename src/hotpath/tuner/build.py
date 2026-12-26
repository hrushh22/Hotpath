"""Fetch llama.cpp at the pinned commit and compile each variant, recording exactly how."""

from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from hotpath.tuner.variants import LLAMA_COMMIT, LLAMA_REPOSITORY, LLAMA_TAG, Variant

RECORD = "builds.json"
Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


class BuildError(RuntimeError):
    pass


def execute(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=3 * 3600)
    except FileNotFoundError:
        return subprocess.CompletedProcess(list(command), 127, "", f"{command[0]} not found")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(list(command), 124, "", "timed out")


def _checked(run: Runner, command: Sequence[str]) -> str:
    done = run(command)
    if done.returncode != 0:
        raise BuildError(f"{' '.join(command[:4])} failed: {(done.stderr or done.stdout).strip()[-2000:]}")
    return done.stdout.strip()


def fetch_source(source: Path, run: Runner = execute) -> Path:
    """A shallow checkout of one commit, checked against the pinned hash."""
    git = ("git", "-C", str(source))
    if not (source / ".git").is_dir():
        source.mkdir(parents=True, exist_ok=True)
        _checked(run, (*git, "init", "--quiet"))
    if run((*git, "rev-parse", "HEAD")).stdout.strip() != LLAMA_COMMIT:
        _checked(run, (*git, "fetch", "--quiet", "--depth", "1", LLAMA_REPOSITORY, LLAMA_COMMIT))
        _checked(run, (*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"))
    head = _checked(run, (*git, "rev-parse", "HEAD"))
    if head != LLAMA_COMMIT:
        raise BuildError(f"checked out {head}, expected {LLAMA_COMMIT}")
    if _checked(run, (*git, "status", "--porcelain", "--untracked-files=no")):
        raise BuildError(f"{source.name} has local changes, so it is not the pinned code")
    return source


def driver_library(maps: Path = Path("/proc/self/maps")) -> str | None:
    """Where the NVIDIA driver library is. Some cloud images, such as Kaggle's, keep it where CMake does not look."""
    try:
        ctypes.CDLL("libcuda.so.1")
        lines = maps.read_text().splitlines()
    except OSError:
        return None
    return next((line[line.index("/") :] for line in lines if "/libcuda.so" in line), None)


def configure_command(source: Path, build: Path, variant: Variant, driver: str | None = None) -> list[str]:
    options = [f"-D{name}={value}" for name, value in variant.options.items()]
    if variant.cuda and driver:
        options.append(f"-DCUDA_cuda_driver_LIBRARY={driver}")
    return ["cmake", "-S", str(source), "-B", str(build), *options]


def compilers(build: Path) -> dict[str, str]:
    """Compiler names and versions, as CMake itself recorded them."""
    found = {}
    for language in ("C", "CXX", "CUDA"):
        for path in build.glob(f"CMakeFiles/*/CMake{language}Compiler.cmake"):
            text = path.read_text()
            values = []
            for key in ("ID", "VERSION"):
                match = re.search(rf'set\(CMAKE_{language}_COMPILER_{key} "([^"]*)"\)', text)
                values.append(match[1] if match else "unknown")
            found[language] = " ".join(values)
    return found


def load_record(work: Path) -> dict[str, Any]:
    path = work / RECORD
    if not path.exists():
        return {"variants": {}}
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def build_variant(source: Path, work: Path, variant: Variant, jobs: int, run: Runner) -> dict[str, Any]:
    build = work / "builds" / variant.name
    shutil.rmtree(build, ignore_errors=True)  # an incremental build would report a false build time
    configure = configure_command(source, build, variant, driver_library() if variant.cuda else None)
    compile_ = ["cmake", "--build", str(build), "--config", "Release", "--target", "llama-bench", "-j", str(jobs)]
    entry: dict[str, Any] = {"status": "failed", "options": dict(variant.options), "jobs": jobs}
    start = time.perf_counter()
    try:
        _checked(run, configure)
        _checked(run, compile_)
    except BuildError as exc:
        return {**entry, "reason": str(exc)}
    binary = build / "bin" / "llama-bench"
    if not binary.is_file():
        return {**entry, "reason": "the build finished but llama-bench is missing"}
    return {
        **entry,
        "status": "built",
        "build_seconds": round(time.perf_counter() - start, 1),
        "compilers": compilers(build),
        "binary": binary.relative_to(work).as_posix(),
    }


def build_all(
    work: Path,
    variants: Sequence[Variant],
    *,
    jobs: int,
    rebuild: bool = False,
    run: Runner = execute,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    work = work.resolve()
    source = fetch_source(work / "llama.cpp", run)
    cmake = run(("cmake", "--version"))
    if cmake.returncode != 0:
        raise BuildError("cmake not found")
    record = load_record(work)
    record.update(tag=LLAMA_TAG, commit=LLAMA_COMMIT, cmake=cmake.stdout.splitlines()[0])
    for variant in variants:
        old = record["variants"].get(variant.name, {})
        if variant.skip:
            record["variants"][variant.name] = {"status": "skipped", "reason": variant.skip}
        elif (
            not rebuild
            and old.get("status") == "built"
            and old.get("options") == dict(variant.options)
            and old.get("commit") == LLAMA_COMMIT
            and (work / old["binary"]).is_file()
        ):
            log(f"{variant.name}: already built")
            continue
        else:
            log(f"{variant.name}: building")
            record["variants"][variant.name] = {
                **build_variant(source, work, variant, jobs, run),
                "commit": LLAMA_COMMIT,
            }
        entry = record["variants"][variant.name]
        log(f"{variant.name}: {entry['status']} {entry.get('reason', '')[-300:]}".rstrip())
        # saved after every variant, so a session that runs out of time keeps what it finished
        (work / RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record
