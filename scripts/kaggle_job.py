"""Run the feasibility check as a private Kaggle T4 job and fetch its result files.

    KAGGLE_API_TOKEN=... python scripts/kaggle_job.py --wait

The job carries `src/` at the current commit, so no GitHub credentials go to Kaggle. It checks Kaggle's own Python
and two clean environments: the newest PyTorch, and PyTorch 2.6, which comes with Triton 3.2, the last series that
listed support for the T4's generation.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "runs"
USER = "hmehta1199"
NAME = "hotpath-probe"
TORCH = {"torch216": "2.16.0", "torch26": "2.6.0"}
MAX_HOURS = 1.0

TEMPLATE = """import base64, io, json, os, subprocess, sys, tarfile

COMMIT, TORCH, BUNDLE = json.loads({payload!r})
print("code at", COMMIT, flush=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))).extractall("/tmp/hotpath", filter="data")
env = dict(os.environ, PYTHONPATH="/tmp/hotpath/src", HOTPATH_COMMIT=COMMIT)


def probe(python, name):
    command = [python, "-u", "-m", "hotpath.probe", "--out", "/kaggle/working", "--name", name]
    subprocess.run(command, env=env, check=True)


probe(sys.executable, "kaggle_t4_system")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
for name, version in TORCH.items():
    folder = "/tmp/" + name
    subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", folder], check=True)
    install = [sys.executable, "-m", "uv", "pip", "install", "-q", "--python", folder + "/bin/python"]
    subprocess.run([*install, "torch==" + version, "numpy==2.*"], check=True)
    probe(folder + "/bin/python", "kaggle_t4_" + name)
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def write_job(folder: Path) -> str:
    if git("status", "--porcelain", "--untracked-files=no", "src"):  # only committed files are sent
        sys.exit("src/ has uncommitted changes: commit first, so the job's code matches a commit")
    commit = git("rev-parse", "HEAD")
    archive = ["git", "archive", "--format=tar.gz", commit, "src"]
    bundle = subprocess.run(archive, cwd=ROOT, check=True, capture_output=True).stdout
    payload = json.dumps([commit, TORCH, base64.b64encode(bundle).decode()])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.py").write_text(TEMPLATE.format(payload=payload), encoding="utf-8")
    metadata = {
        "id": f"{USER}/{NAME}",
        "title": NAME,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return commit


def status() -> str:
    done = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{NAME}"], capture_output=True, text=True)
    lines = (done.stdout + done.stderr).strip().splitlines()
    return lines[-1] if lines else "no status"


def download() -> Path:
    folder = SCRATCH / "output" / NAME
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    command = ["kaggle", "kernels", "output", f"{USER}/{NAME}", "-p", str(folder)]
    subprocess.run(command, check=True, capture_output=True)
    return folder


def wait(commit: str, poll: int = 60) -> tuple[str, Path]:
    """A finished status can still describe the previous run, so it only counts once the log names this commit."""
    deadline = time.monotonic() + (MAX_HOURS + 2) * 3600
    while time.monotonic() < deadline:
        line = status()
        if any(word in line.upper() for word in ("COMPLETE", "ERROR", "CANCEL")):
            folder = download()
            if any(f"code at {commit}" in log.read_text(errors="replace") for log in folder.glob("*.log")):
                return line, folder
        time.sleep(poll)
    sys.exit("gave up waiting; the job may still be queued on Kaggle")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wait", action="store_true", help="wait for the job, then fetch its results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    folder = SCRATCH / "jobs" / NAME
    commit = write_job(folder)
    print(f"{NAME}: code at {commit[:7]}", flush=True)
    if args.dry_run:
        return
    push = ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"]
    subprocess.run([*push, "--timeout", str(int(MAX_HOURS * 3600))], check=True)
    if args.wait:
        line, output = wait(commit)
        print(line)
        results = sorted(output.glob("kaggle_t4_*.json"))
        (ROOT / "results/probe").mkdir(parents=True, exist_ok=True)
        for file in results:
            shutil.copy(file, ROOT / "results/probe" / file.name)
        print(f"{len(results)} result files in results/probe; log in {output}")
        if "COMPLETE" not in line.upper():
            sys.exit(1)


if __name__ == "__main__":
    main()
