"""Run a Hotpath step as a private Kaggle job and fetch its result files.

    KAGGLE_API_TOKEN=... python scripts/kaggle_job.py probe --wait
    KAGGLE_API_TOKEN=... python scripts/kaggle_job.py kernel-tests --wait

The job carries `src/` and `tests/` at the current commit, so no GitHub credentials go to Kaggle.
`--dry-run` writes the job without pushing it.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "runs"
USER = "hmehta1199"


@dataclass(frozen=True)
class Job:
    results: str  # folder under results/ for the JSON files the job writes
    max_hours: float
    steps: str  # Python run inside the job, with `environment` and `module` available
    gpu: bool = True


JOBS = {
    # Kaggle's own Python, the newest PyTorch, and PyTorch 2.6, which comes with Triton 3.2: the last series that
    # listed support for the T4's generation
    "probe": Job(
        "probe",
        1.0,
        """
module(sys.executable, "hotpath.probe", "--name", "kaggle_t4_system")
for name, version in (("torch216", "2.16.0"), ("torch26", "2.6.0")):
    module(environment(name, "torch==" + version), "hotpath.probe", "--name", "kaggle_t4_" + name)
""",
    ),
    "kernel-tests": Job(
        "kernels",
        0.5,
        """
python = environment("kernels", "torch==2.16.0", "pytest==9.2.0")
tests = CODE + "/tests/test_kernels_gpu.py"
module(python, "hotpath.gputests", "--tests", tests, "--name", "correctness_t4", check=False)
module(python, "hotpath.kernels.tune", "--name", "tuning_t4")
""",
    ),
    "kernel-speed": Job(
        "kernels",
        1.0,
        """
python = environment("kernels", "torch==2.16.0")
module(python, "hotpath.kernels.bench", "--name", "speed_t4")
""",
    ),
    "model-speed": Job(
        "kernels",
        1.5,
        """
python = environment("kernels", "torch==2.16.0", "transformers==5.20.2")
os.environ.update(PYTHONPATH=CODE + "/src")
subprocess.run([python, "-m", "hotpath.serving", "fetch", "base", "--dir", "/tmp/models"], check=True)
module(python, "hotpath.kernels.model", "--model", "/tmp/models/base", "--name", "model_t4")
""",
    ),
    # Exploratory: builds every CPU variant and times each once, to see what fits in a session. The final grid is
    # pre-registered after this run, and its samples are not reused.
    "tuner-cpu-smoke": Job(
        "tuner",
        6.0,
        """
def sh(*command):
    subprocess.run(command, check=True)


WORK, BUILDS = "/tmp/tuner", "/tmp/tuner/builds"
cli = [sys.executable, "-u", "-m", "hotpath.cli"]
os.environ.update(PYTHONPATH=CODE + "/src", HOTPATH_COMMIT=COMMIT)
sh(*cli, "detect")
sh(*cli, "build", "--work", WORK)
sh("cmake", "--build", BUILDS + "/native", "--target", "llama-quantize", "-j", "4")
sh(sys.executable, "-m", "hotpath.serving", "fetch", "base", "gguf-q8", "--dir", "/tmp/models")
sh(sys.executable, "-m", "pip", "install", "-q", "uv")
sh(sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", "/tmp/convert")
requirements = WORK + "/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
sh(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", "/tmp/convert/bin/python", "-r", requirements)
convert = ["/tmp/convert/bin/python", WORK + "/llama.cpp/convert_hf_to_gguf.py", "/tmp/models/base"]
sh(*convert, "--outtype", "f16", "--outfile", "/tmp/models/f16.gguf")
q4 = "/tmp/models/Qwen3-1.7B-Q4_K_M.gguf"
sh(BUILDS + "/native/bin/llama-quantize", "/tmp/models/f16.gguf", q4, "Q4_K_M")
models = [q4, "/tmp/models/gguf-q8/Qwen3-1.7B-Q8_0.gguf"]
sizes = ["--prompt", "128", "--gen", "32", "--batch", "2048", "--ubatch", "128", "512"]
out = ["--rounds", "1", "--out", "/kaggle/working", "--name", "smoke_kaggle_cpu"]
sh(*cli, "bench", "--work", WORK, "--model", *models, *sizes, *out)
""",
        gpu=False,
    ),
}

TEMPLATE = """import base64, io, json, os, subprocess, sys, tarfile

COMMIT, BUNDLE = json.loads({payload!r})
CODE = "/tmp/hotpath"
print("code at", COMMIT, flush=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))).extractall(CODE, filter="data")


def environment(name, *packages):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    folder = "/tmp/env-" + name
    subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", folder], check=True)
    install = [sys.executable, "-m", "uv", "pip", "install", "-q", "--python", folder + "/bin/python"]
    subprocess.run([*install, "numpy==2.5.5", *packages], check=True)
    return folder + "/bin/python"


def module(python, name, *args, check=True):
    env = dict(os.environ, PYTHONPATH=CODE + "/src", HOTPATH_COMMIT=COMMIT)
    subprocess.run([python, "-u", "-m", name, "--out", "/kaggle/working", *args], env=env, check=check)

{steps}"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def write_job(folder: Path, name: str, job: Job) -> str:
    if git("status", "--porcelain", "--untracked-files=no", "src", "tests"):  # only committed files are sent
        sys.exit("src/ or tests/ has uncommitted changes: commit first, so the job's code matches a commit")
    commit = git("rev-parse", "HEAD")
    archive = ["git", "archive", "--format=tar.gz", commit, "src", "tests"]
    bundle = subprocess.run(archive, cwd=ROOT, check=True, capture_output=True).stdout
    payload = json.dumps([commit, base64.b64encode(bundle).decode()])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.py").write_text(TEMPLATE.format(payload=payload, steps=job.steps), encoding="utf-8")
    metadata = {
        "id": f"{USER}/{name}",
        "title": name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": job.gpu,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return commit


def push(folder: Path, job: Job) -> None:
    """The Kaggle CLI exits with 0 even when Kaggle refuses the job, for example when the GPU quota is used up."""
    command = ["kaggle", "kernels", "push", "-p", str(folder), "--timeout", str(int(job.max_hours * 3600))]
    if job.gpu:
        command += ["--accelerator", "NvidiaTeslaT4"]
    done = subprocess.run(command, capture_output=True, text=True)
    text = (done.stdout + done.stderr).strip()
    print(text, flush=True)
    if done.returncode != 0 or "error" in text.lower():
        sys.exit("Kaggle did not accept the job")


def status(name: str) -> str:
    done = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{name}"], capture_output=True, text=True)
    lines = (done.stdout + done.stderr).strip().splitlines()
    return lines[-1] if lines else "no status"


def download(name: str) -> Path:
    folder = SCRATCH / "output" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    command = ["kaggle", "kernels", "output", f"{USER}/{name}", "-p", str(folder)]
    subprocess.run(command, check=True, capture_output=True)
    return folder


def wait(name: str, commit: str, max_hours: float, poll: int = 60) -> tuple[str, Path]:
    """A finished status can still describe the previous run, so it only counts once the log names this commit."""
    deadline = time.monotonic() + (max_hours + 2) * 3600
    while time.monotonic() < deadline:
        line = status(name)
        if any(word in line.upper() for word in ("COMPLETE", "ERROR", "CANCEL")):
            folder = download(name)
            if any(f"code at {commit}" in log.read_text(errors="replace") for log in folder.glob("*.log")):
                return line, folder
        time.sleep(poll)
    sys.exit("gave up waiting; the job may still be queued on Kaggle")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=list(JOBS))
    ap.add_argument("--wait", action="store_true", help="wait for the job, then fetch its results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    job, name = JOBS[args.job], f"hotpath-{args.job}"
    folder = SCRATCH / "jobs" / name
    commit = write_job(folder, name, job)
    print(f"{name}: code at {commit[:7]}", flush=True)
    if args.dry_run:
        return
    push(folder, job)
    if args.wait:
        line, output = wait(name, commit, job.max_hours)
        print(line)
        results = sorted(output.glob("*.json"))
        target = ROOT / "results" / job.results
        target.mkdir(parents=True, exist_ok=True)
        for file in results:
            shutil.copyfile(file, target / file.name)
        print(f"{len(results)} result files in results/{job.results}; log in {output}")
        if "COMPLETE" not in line.upper():
            sys.exit(1)


if __name__ == "__main__":
    main()
