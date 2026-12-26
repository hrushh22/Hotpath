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


# steps shared by the llama.cpp jobs
SHELL = """
def sh(*command, check=True, **env):
    done = subprocess.run(command, check=check, env=dict(os.environ, **env))
    return done.returncode


WORK, BUILDS = "/tmp/tuner", "/tmp/tuner/builds"
cli = [sys.executable, "-u", "-m", "hotpath.cli"]
os.environ.update(PYTHONPATH=CODE + "/src", HOTPATH_COMMIT=COMMIT)
os.environ["PATH"] += ":/usr/local/cuda/bin"
sh(*cli, "detect")
"""

# The official fp16 weights as GGUF, and 4-bit weights made from them. QUANTIZER is the build to take the tool from.
GGUF = """
sh("cmake", "--build", BUILDS + "/" + QUANTIZER, "--target", "llama-quantize", "-j", "4")
sh(sys.executable, "-m", "hotpath.serving", "fetch", "base", "gguf-q8", "--dir", "/tmp/models")
sh(sys.executable, "-m", "pip", "install", "-q", "uv")
sh(sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", "/tmp/convert")
requirements = WORK + "/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
sh(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", "/tmp/convert/bin/python", "-r", requirements)
convert = ["/tmp/convert/bin/python", WORK + "/llama.cpp/convert_hf_to_gguf.py", "/tmp/models/base"]
sh(*convert, "--outtype", "f16", "--outfile", "/tmp/models/f16.gguf")
q4, q8 = "/tmp/models/Qwen3-1.7B-Q4_K_M.gguf", "/tmp/models/gguf-q8/Qwen3-1.7B-Q8_0.gguf"
sh(BUILDS + "/" + QUANTIZER + "/bin/llama-quantize", "/tmp/models/f16.gguf", q4, "Q4_K_M")
"""

# adds llama-server to the build in `folder`
LLAMA_SERVER = """
options = ["-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"]
sh("cmake", "-S", WORK + "/llama.cpp", "-B", folder, *options)
sh("cmake", "--build", folder, "--target", "llama-server", "-j", "4")
"""

# Two planned sessions, because Kaggle may give them different CPUs
CPU_SEARCH = """
SEARCHED, REFERENCE = ["avx2", "avx512", "avx512vnni", "amx", "native"], ["portable", "sse42", "avx"]
sh(*cli, "build", "--work", WORK, "--variants", *SEARCHED, *REFERENCE)
QUANTIZER = "native"
"""
CPU_SEARCH_RUN = """
common = ["--work", WORK, "--model", q4, q8, "--batch", "2048", "--out", "/kaggle/working"]
space = ["--prompt", "256", "--gen", "64", "--ubatch", "128", "512", "--mode", "both"]
sh(*cli, "recommend", *common, *space, "--variants", *SEARCHED, "--name", "kaggle_cpu_" + SESSION)
default = ["--prompt", "64", "--gen", "16", "--ubatch", "512", "--threads", "2", "--flash-attn", "auto"]
name = "kaggle_cpu_" + SESSION + "_reference"
sh(*cli, "bench", *common, *default, "--rounds", "10", "--variants", *REFERENCE, "avx2", "--name", name)
"""


def cpu_search(session: int) -> Job:
    steps = SHELL + CPU_SEARCH + GGUF + f'\nSESSION = "{session}"\n' + CPU_SEARCH_RUN
    return Job("tuner", 11.5, steps, gpu=False)


JOBS = {
    "tuner-cpu-1": cpu_search(1),
    "tuner-cpu-2": cpu_search(2),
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
module(python, "hotpath.gputests", "--tests", tests, "--name", "correctness_t4")
""",
    ),
    # Chooses K2's block sizes. Kept apart from the tests, so that repeating those cannot change the choice.
    "kernel-tuning": Job(
        "kernels",
        0.5,
        """
python = environment("kernels", "torch==2.16.0")
module(python, "hotpath.kernels.tune", "--name", "tuning_t4")
module(python, "hotpath.kernels.tune", "--only", "expand", "--name", "tuning_expand_t4")
""",
    ),
    "kernel-speed": Job(
        "kernels",
        1.5,
        """
python = environment("kernels", "torch==2.16.0", "bitsandbytes==0.51.0")
module(python, "hotpath.kernels.bench", "--name", "speed_t4")
module(python, "hotpath.kernels.bench", "--kernels", "K2", "--name", "w4_speed_t4")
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
    # Explains the result of model-speed
    "bottleneck": Job(
        "kernels",
        0.5,
        """
python = environment("kernels", "torch==2.16.0", "transformers==5.20.2")
os.environ.update(PYTHONPATH=CODE + "/src")
subprocess.run([python, "-m", "hotpath.serving", "fetch", "base", "--dir", "/tmp/models"], check=True)
module(python, "hotpath.kernels.bottleneck", "--model", "/tmp/models/base", "--name", "bottleneck_t4")
""",
    ),
    # Exploratory: builds every CPU variant and times each once, to see what fits in a session. The final grid is
    # pre-registered after this run, and its samples are not reused.
    "tuner-cpu-smoke": Job(
        "tuner",
        6.0,
        SHELL
        + """
sh(*cli, "build", "--work", WORK)
QUANTIZER = "native"
"""
        + GGUF
        + """
sizes = ["--prompt", "128", "--gen", "32", "--batch", "2048", "--ubatch", "128", "512"]
out = ["--rounds", "1", "--out", "/kaggle/working", "--name", "smoke_kaggle_cpu"]
sh(*cli, "bench", "--work", WORK, "--model", q4, q8, *sizes, *out)
""",
        gpu=False,
    ),
    # Everything the GPU jobs do that a CPU can check, so that mistakes don't cost GPU hours. Nothing here is a result.
    "rehearsal": Job(
        "rehearsal",
        3.0,
        SHELL
        + """
failed = []


def step(name, *command, **env):
    print("STEP", name, flush=True)
    if sh(*command, check=False, **env):
        failed.append(name)


packages = ["torch==2.16.0", "transformers==5.20.2", "bitsandbytes==0.51.0", "pytest==9.2.0"]
kernels = environment("kernels", *packages)
step("kernel imports", kernels, "-c", "import bitsandbytes, hotpath.kernels.w4, hotpath.kernels.tune")
vllm = environment("vllm", *VLLM, numpy="2.4.6")
step("vllm imports", vllm, "-c", "import vllm, bitsandbytes, hotpath.serving.cli; print(vllm.__version__)")
flags = [
    "from pathlib import Path",
    "from vllm.platforms import current_platform",
    "type(current_platform).device_type = 'cpu'  # vLLM's parser refuses to start on a machine without a GPU",
    "from vllm.engine.arg_utils import EngineArgs",
    "from vllm.entrypoints.common.cli_args import make_arg_parser",
    "from vllm.utils.argparse_utils import FlexibleArgumentParser",
    "from hotpath.serving.servers import vllm",
    "command = vllm('vllm', Path('m'), port=1, context=648, quantization='bitsandbytes').command",
    "args = make_arg_parser(FlexibleArgumentParser()).parse_args(command[3:])",
    "assert (args.dtype, args.max_model_len, args.quantization) == ('float16', 648, 'bitsandbytes'), args",
    "assert args.enable_prefix_caching is False and args.generation_config == 'vllm', args",
    "print('vLLM accepts the command')",
]
step("vllm options", vllm, "-c", chr(10).join(flags))
sh(*cli, "build", "--work", WORK, "--variants", "native")
QUANTIZER = "native"
folder = BUILDS + "/native"
"""
        + LLAMA_SERVER
        + GGUF
        + """
tokenizer = "/tmp/models/base"
step("model", kernels, "-m", "pytest", "-q", "-rs", CODE + "/tests/test_model_run.py", HOTPATH_TOKENIZER=tokenizer)
small = ["--prompt-tokens", "64", "--output-tokens", "8", "--rounds", "1", "--levels", "1,2", "--requests", "2,2"]
for name, path in (("fp16", "/tmp/models/f16.gguf"), ("q4", q4)):
    server = ["llamacpp", "--binary", folder + "/bin/llama-server", "--model", path, "--format", name]
    step("llama-server " + name, kernels, "-m", "hotpath.serving", "run", *server, *small, "--out", "/tmp/x.json")
sizes = ["--prompt", "64", "--gen", "8", "--batch", "2048", "--ubatch", "256", "512", "--threads", "2"]
search = ["--mode", "both", "--full-rounds", "2", "--confirm-rounds", "10", "--baseline", "native", "--out", "/tmp"]
step("tuner search", *cli, "recommend", "--work", WORK, "--model", q4, *sizes, *search)
print("REHEARSAL", "failed: " + ", ".join(failed) if failed else "all steps passed", flush=True)
sys.exit(bool(failed))
""",
        gpu=False,
    ),
    "tuner-gpu": Job(
        "tuner",
        5.0,
        SHELL
        + """
sh(*cli, "build", "--work", WORK, "--variants", "cuda-this-gpu", "cuda-all")
QUANTIZER = "cuda-this-gpu"
"""
        + GGUF
        + """
sizes = ["--prompt", "2048", "--gen", "128", "--batch", "2048", "--ubatch", "256", "512", "1024", "2048"]
search = ["--mode", "both", "--threads", "2", "--out", "/kaggle/working", "--name", "kaggle_t4"]
sh(*cli, "recommend", "--work", WORK, "--model", q4, q8, *sizes, *search)
""",
    ),
    # The servers take turns, and the second pass runs in the opposite order. One failed run must not cost the others.
    "serving": Job(
        "serving",
        5.0,
        SHELL
        + """
sh(*cli, "build", "--work", WORK, "--variants", "cuda-this-gpu")
QUANTIZER = "cuda-this-gpu"
folder = BUILDS + "/cuda-this-gpu"
"""
        + LLAMA_SERVER
        + GGUF
        + """
python = environment("vllm", *VLLM, numpy="2.4.6")
os.environ["PATH"] = "/tmp/env-vllm/bin:" + os.environ["PATH"]
llama = ["llamacpp", "--binary", folder + "/bin/llama-server", "--model"]
vllm = ["vllm", "--binary", "/tmp/env-vllm/bin/vllm", "--model", "/tmp/models/base"]
order = [
    ("llamacpp_fp16", [*llama, "/tmp/models/f16.gguf", "--format", "fp16"]),
    ("vllm_fp16", [*vllm, "--format", "fp16"]),
    ("llamacpp_q4", [*llama, q4, "--format", "q4"]),
    ("vllm_q4", [*vllm, "--format", "q4"]),
]
failed = []
for number, runs in enumerate((order, order[::-1]), start=1):
    for name, options in runs:
        name = name + "_pass" + str(number)
        files = ["--out", "/kaggle/working/" + name + ".json", "--log", "/kaggle/working/" + name + ".txt"]
        if sh(python, "-u", "-m", "hotpath.serving", "run", *options, *files, check=False):
            failed.append(name)
if failed:
    sys.exit("failed: " + ", ".join(failed))
""",
    ),
}

TEMPLATE = """import base64, io, json, os, subprocess, sys, tarfile

COMMIT, BUNDLE = json.loads({payload!r})
CODE = "/tmp/hotpath"
VLLM = ("vllm==0.35.0", "vllm-bnb-plugin==0.0.3", "bitsandbytes==0.51.0")  # vLLM needs NumPy below 2.5
print("code at", COMMIT, flush=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))).extractall(CODE, filter="data")


def environment(name, *packages, numpy="2.5.5"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    folder = "/tmp/env-" + name
    subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", folder], check=True)
    install = [sys.executable, "-m", "uv", "pip", "install", "-q", "--python", folder + "/bin/python"]
    subprocess.run([*install, "numpy==" + numpy, *packages], check=True)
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
