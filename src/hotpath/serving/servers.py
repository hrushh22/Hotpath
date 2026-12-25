"""Start llama.cpp server or vLLM, wait until it is healthy, and always take down its whole process group.

Flags follow llama.cpp tools/server/README.md at commit 7b923e60af99239b876f33c192b736623ab573cf and the vLLM
v0.35.0 sources and docs.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Self

HOST = "127.0.0.1"
MODEL_NAME = "qwen3-1.7b"
# the health check must never go through a proxy from the environment
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ServerError(RuntimeError):
    """The server did not start or stopped working. The message ends with the tail of its log."""


@dataclass(frozen=True)
class Spec:
    name: str
    command: list[str]
    port: int
    env: Mapping[str, str] = field(default_factory=dict)
    version_command: list[str] | None = None
    extra_body: Mapping[str, object] = field(default_factory=dict)


def free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return int(s.getsockname()[1])


def llamacpp(
    binary: str, model: Path, *, port: int, slots: int, context: int, seed: int = 0, tuned: Sequence[str] = ()
) -> Spec:
    """`context` is what one request needs. The server splits --ctx-size evenly between its slots.

    `tuned` holds extra flags. Without any, the server picks its own thread count and batch sizes.
    """
    command = [
        binary,
        "--model", str(model),
        "--alias", MODEL_NAME,
        "--host", HOST,
        "--port", str(port),
        "--gpu-layers", "all",
        "--fit", "off",  # fail loudly instead of silently shrinking a setting to fit memory
        "--parallel", str(slots),
        "--ctx-size", str(slots * context),
        "--no-kv-unified",
        "--cont-batching",
        "--no-cache-prompt",
        "--cache-ram", "0",
        "--seed", str(seed),
        "--no-ui",
        *tuned,
    ]  # fmt: skip
    return Spec(
        "llama.cpp",
        command,
        port,
        env={"CUDA_VISIBLE_DEVICES": "0"},
        version_command=[binary, "--version"],
        extra_body={"cache_prompt": False},
    )


def vllm(binary: str, model: Path, *, port: int, context: int, quantization: str | None = None, seed: int = 0) -> Spec:
    """fp16 is forced: the model's own type is bf16, which the T4 lacks."""
    command = [
        binary, "serve", str(model),
        "--served-model-name", MODEL_NAME,
        "--host", HOST,
        "--port", str(port),
        "--dtype", "float16",
        "--max-model-len", str(context),
        "--no-enable-prefix-caching",
        "--generation-config", "vllm",  # otherwise the model repo's sampling defaults apply
        "--seed", str(seed),
    ]  # fmt: skip
    if quantization:
        command += ["--quantization", quantization]
    env = {"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
    return Spec("vllm", command, port, env=env)


class Server:
    """Context manager around one server process."""

    def __init__(self, spec: Spec, log: Path, *, start_timeout: float = 900, stop_timeout: float = 30) -> None:
        self.spec = spec
        self.log = log
        self.start_timeout = start_timeout
        self.stop_timeout = stop_timeout
        self.startup_s: float | None = None
        self.version: str | None = None
        self._process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self._check_port_free()
        self.version = self._version()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with self.log.open("wb") as out:
            try:
                # its own session, so the workers it spawns can be stopped with it
                self._process = subprocess.Popen(
                    self.spec.command,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, **self.spec.env},
                    start_new_session=True,
                )
            except OSError as exc:
                raise ServerError(f"could not start {self.spec.name}: {exc}") from exc
        try:
            self._wait_healthy(started)
        except BaseException:
            self.stop()
            raise
        self.startup_s = time.monotonic() - started
        return self

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.stop()

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process else None

    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def get(self, path: str, timeout: float = 5) -> str | None:
        """Body of a 200 answer, or None."""
        try:
            with _DIRECT.open(f"http://{HOST}:{self.spec.port}{path}", timeout=timeout) as answer:
                return str(answer.read().decode(errors="replace")) if answer.status == 200 else None
        except (urllib.error.URLError, OSError):
            return None

    def log_tail(self, size: int = 4000) -> str:
        if not self.log.exists():
            return ""
        with self.log.open("rb") as f:
            f.seek(max(0, self.log.stat().st_size - size))
            return f.read().decode(errors="replace")

    def failure(self, reason: str) -> ServerError:
        return ServerError(f"{self.spec.name} {reason}. End of {self.log}:\n{self.log_tail()}")

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        self._signal(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + self.stop_timeout
        while time.monotonic() < deadline:
            process.poll()  # reap the parent, or it keeps the group alive
            if not self._signal(process.pid, 0):
                process.wait(timeout=self.stop_timeout)  # it can have exited since the poll above
                return
            time.sleep(0.05)
        self._signal(process.pid, signal.SIGKILL)
        process.wait(timeout=self.stop_timeout)

    @staticmethod
    def _signal(group: int, number: int) -> bool:
        """False once nothing in the group is left to signal."""
        try:
            os.killpg(group, number)
        except (ProcessLookupError, PermissionError):  # macOS says "permission" for a group of only zombies
            return False
        return True

    def _check_port_free(self) -> None:
        """Otherwise an old server on the port would pass the health check and be measured instead."""
        with socket.socket() as s:
            if s.connect_ex((HOST, self.spec.port)) == 0:
                raise ServerError(f"port {self.spec.port} is already in use")

    def _version(self) -> str | None:
        if self.spec.version_command is None:
            return None
        try:
            done = subprocess.run(
                self.spec.version_command,
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, **self.spec.env},
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return (done.stdout + done.stderr).strip()[-500:] or None  # llama.cpp prints its version to stderr

    def _wait_healthy(self, started: float) -> None:
        while time.monotonic() - started < self.start_timeout:
            if not self.alive():
                assert self._process is not None
                raise self.failure(f"exited with code {self._process.returncode} during startup")
            if self.get("/health") is not None:
                if self.version is None:
                    self.version = self.get("/version")
                return
            time.sleep(0.2)
        raise self.failure(f"was not healthy after {self.start_timeout} s")
