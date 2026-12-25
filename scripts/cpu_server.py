"""Run the CPU experiments on a large Linux server, one after the other.

    python3 scripts/cpu_server.py ROOT

Everything it creates stays under ROOT (tools, caches, builds, models, results), so deleting ROOT removes all of it.
It installs nothing system-wide, changes no settings and needs no root rights. A stage that already
finished is skipped, so the script can be started again. It waits for an idle machine before each stage and stops at the
time limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
UV_URL = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz"
UV_SHA256 = "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9"
SEARCHED = ["avx2", "avx512", "avx512vnni", "amx", "native"]
REFERENCE = ["portable", "sse42", "avx"]
MAX_GB = 60


class Runner:
    def __init__(self, root: Path, hours: float) -> None:
        self.root = root
        self.deadline = time.monotonic() + hours * 3600
        self.out = root / "results"
        self.work = root / "tuner"
        self.models = root / "models"
        self.python = root / "env/bin/python"
        self.uv = root / "tools/uv"
        for folder in (self.out, self.models, root / "tools", root / "tmp"):
            folder.mkdir(parents=True, exist_ok=True)
        self.env = {
            **os.environ,
            "HOME": str(root),  # caches land here, and result files show this folder as "~"
            "TMPDIR": str(root / "tmp"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "UV_CACHE_DIR": str(root / "cache/uv"),
            "UV_PYTHON_INSTALL_DIR": str(root / "tools/python"),
            "PYTHONPATH": str(CODE / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def sh(self, *command: object) -> None:
        """Run a command, and stop its whole process group at the time limit."""
        words = [str(c) for c in command]
        print("+", " ".join(words).replace(str(self.root), "~"), flush=True)
        process = subprocess.Popen(words, env=self.env, cwd=self.root, start_new_session=True)
        try:
            code = process.wait(timeout=max(1.0, self.deadline - time.monotonic()))
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            raise
        if code:
            raise subprocess.CalledProcessError(code, words[:4])

    def hotpath(self, *args: object) -> None:
        self.sh(self.python, "-u", "-m", "hotpath.cli", *args)

    def serving(self, *args: object) -> None:
        self.sh(self.python, "-u", "-m", "hotpath.serving", *args)

    def wait_until_idle(self) -> None:
        """Someone else's work would spoil the timings, and ours would slow theirs down."""
        for _ in range(60):
            if os.getloadavg()[0] < 2:
                return
            time.sleep(30)
        sys.exit("the machine stayed busy for 30 minutes, so nothing more was started")

    def check_disk(self) -> None:
        used = int(subprocess.check_output(["du", "-sk", str(self.root)]).split()[0]) / 1e6
        print(f"disk used: {used:.1f} GB", flush=True)
        if used > MAX_GB:
            sys.exit(f"more than {MAX_GB} GB used")

    def setup(self) -> None:
        if not self.uv.exists():
            archive = self.root / "tools/uv.tar.gz"
            urllib.request.urlretrieve(UV_URL, archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != UV_SHA256:
                sys.exit("the uv download does not match its published checksum")
            with tarfile.open(archive) as tar:
                tar.extractall(self.root / "tools", filter="data")
            shutil.move(self.root / "tools/uv-x86_64-unknown-linux-gnu/uv", self.uv)
        if not self.python.exists():
            self.sh(self.uv, "venv", "-q", "--python", "3.12", self.root / "env")
            self.sh(self.uv, "pip", "install", "-q", "--python", self.python, "numpy==2.5.5")
        self.hotpath("detect")
        self.hotpath("build", "--work", self.work, "--variants", *SEARCHED, *REFERENCE)
        jobs = str(os.cpu_count())
        source = self.work / "llama.cpp"
        for name in ("avx2", "avx512", "native"):
            folder = self.work / "builds" / name
            if (folder / "bin/llama-server").exists() or not folder.exists():
                continue
            flags = ["-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"]
            self.sh("cmake", "-S", source, "-B", folder, *flags)
            self.sh("cmake", "--build", folder, "--target", "llama-server", "llama-quantize", "-j", jobs)
        self.serving("fetch", "base", "gguf-q8", "gguf-8b", "--dir", self.models)
        if not self.q4.exists():
            convert = self.root / "convert"
            self.sh(self.uv, "venv", "-q", "--clear", "--python", "3.12", convert)
            wanted = source / "requirements/requirements-convert_hf_to_gguf.txt"
            self.sh(self.uv, "pip", "install", "-q", "--python", convert / "bin/python", "-r", wanted)
            f16, partial = self.root / "tmp/f16.gguf", self.root / "tmp/q4.gguf"
            script = source / "convert_hf_to_gguf.py"
            base = self.models / "base"
            self.sh(convert / "bin/python", script, base, "--outtype", "f16", "--outfile", f16)
            self.sh(self.work / "builds/native/bin/llama-quantize", f16, partial, "Q4_K_M")
            partial.replace(self.q4)
            f16.unlink()
        self.check_disk()

    @property
    def q4(self) -> Path:
        return self.models / "Qwen3-1.7B-Q4_K_M.gguf"

    @property
    def small(self) -> list[Path]:
        return [self.q4, self.models / "gguf-q8/Qwen3-1.7B-Q8_0.gguf"]

    @property
    def large(self) -> list[Path]:
        return [self.models / "gguf-8b/Qwen3-8B-Q4_K_M.gguf", self.models / "gguf-8b/Qwen3-8B-Q8_0.gguf"]

    def search(self, name: str, models: list[Path], mode: str, seed: int) -> None:
        space = ["--batch", 2048, "--ubatch", 128, 512, "--threads", 16, 32, 64, "--prompt", 256, "--gen", 64]
        self.hotpath(
            "recommend", "--work", self.work, "--out", self.out, "--name", name, "--model", *models, *space,
            "--variants", *SEARCHED, "--mode", mode, "--seed", seed,
        )  # fmt: skip

    def bench(self, name: str, models: list[Path], *options: object) -> None:
        defaults = ["--batch", 2048, "--ubatch", 512, "--flash-attn", "auto", "--rounds", 10]
        self.hotpath(
            "bench", "--work", self.work, "--out", self.out, "--name", name, "--model", *models, *defaults, *options
        )

    def serve(self) -> None:
        report = json.loads((self.out / "server_cpu_1.json").read_text())
        best = report["models_done"][self.q4.name]["winner"]
        tuned = ["--threads", best["threads"], "--ubatch", best["ubatch"], "--flash-attn", best["flash_attn"]]
        order = [("default", "avx2", []), ("tuned", best["variant"], tuned)]
        load = ["--prompt-tokens", 256, "--output-tokens", 64, "--requests", "8,8,32"]
        for number, runs in enumerate((order, order[::-1]), start=1):
            for name, build, options in runs:
                out = self.out / f"serving_{name}_pass{number}.json"
                if out.exists() and json.loads(out.read_text())["complete"]:
                    continue
                self.wait_until_idle()
                binary = self.work / "builds" / build / "bin/llama-server"
                self.serving(
                    "run", "llamacpp", "--binary", binary, "--model", self.q4, "--format", "q4", "--out", out,
                    "--log", self.root / f"serving_{name}_{number}.log", *load, *options,
                )  # fmt: skip

    def done(self, name: str) -> bool:
        """A stage leaves a marker once it finished without an error."""
        return (self.root / f"{name}.done").exists()

    def run(self) -> None:
        reference = ["--threads", 32, "--prompt", 64, "--gen", 16, "--variants", *REFERENCE, "avx2"]
        placed = ["--threads", 16, 32, "--prompt", 256, "--gen", 64, "--variants", "avx2"]
        placed += ["--placement", "any", "one-cpu", "interleave"]
        stages = {
            "setup": self.setup,
            "server_cpu_1": lambda: self.search("server_cpu_1", self.small, "both", 0),
            "server_cpu_1_reference": lambda: self.bench("server_cpu_1_reference", self.small, *reference),
            "server_cpu_2": lambda: self.search("server_cpu_2", self.small, "both", 1),
            "server_cpu_8b_1": lambda: self.search("server_cpu_8b_1", self.large, "halving", 0),
            "server_cpu_placement": lambda: self.bench("server_cpu_placement", [*self.small, *self.large], *placed),
            "serving": self.serve,
        }
        failed = []
        for name, stage in stages.items():
            if self.done(name):
                continue
            self.wait_until_idle()
            started = time.monotonic()
            try:
                stage()
            except subprocess.CalledProcessError as exc:
                print(f"FAILED {name}: exit code {exc.returncode}", flush=True)
                failed.append(name)
                if name == "setup":
                    break
                continue
            except subprocess.TimeoutExpired:
                sys.exit(f"time limit reached during {name}")
            (self.root / f"{name}.done").touch()
            print(f"DONE {name} in {(time.monotonic() - started) / 60:.0f} min", flush=True)
        if failed:
            sys.exit("failed: " + ", ".join(failed))
        print("ALL DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--hours", type=float, default=15.5)
    args = ap.parse_args()
    if not os.environ.get("HOTPATH_COMMIT"):
        sys.exit("set HOTPATH_COMMIT, so the results name the code they came from")
    Runner(args.root.resolve(), args.hours).run()


if __name__ == "__main__":
    main()
