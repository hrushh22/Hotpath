"""Serving comparison.

python -m hotpath.serving fetch base --dir models
python -m hotpath.serving run llamacpp --model model.gguf --format fp16 --out results/serving/llamacpp_fp16.json
python -m hotpath.serving run vllm --model models/base --format q4 --out results/serving/vllm_q4.json
python -m hotpath.serving summary results/serving/*.json
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path
from types import FrameType

from hotpath.serving import bench, models, report, servers
from hotpath.serving.workload import Workload

VLLM_QUANTIZATION = {"fp16": None, "q4": "bitsandbytes", "q8": None}  # the GPTQ checkpoint declares its own


def _numbers(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m hotpath.serving", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = ap.add_subparsers(dest="action", required=True)
    get = commands.add_parser("fetch", help="download pinned official model files and check their hashes")
    get.add_argument("repos", nargs="+", choices=list(models.REPOS))
    get.add_argument("--dir", type=Path, default=Path("models"))

    run = commands.add_parser("run", help="start a server, load it, stop it, save the raw results")
    run.add_argument("server", choices=["llamacpp", "vllm"])
    run.add_argument("--model", type=Path, required=True, help="GGUF file, or model directory for vLLM")
    run.add_argument("--format", choices=list(VLLM_QUANTIZATION), required=True, help="which weights --model holds")
    run.add_argument("--binary", help="llama-server or vllm (default: found on PATH)")
    run.add_argument("--threads", type=int, help="llama.cpp only (default: the server decides)")
    run.add_argument("--ubatch", type=int, help="llama.cpp only (default: the server decides)")
    run.add_argument("--flash-attn", choices=["on", "off", "auto"], help="llama.cpp only (default: the server decides)")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--log", type=Path, help="server log (default: under runs/serving)")
    run.add_argument("--port", type=int, default=0, help="0 picks a free port")
    default = Workload()
    run.add_argument("--prompt-tokens", type=int, default=default.prompt_tokens)
    run.add_argument("--output-tokens", type=int, default=default.output_tokens)
    run.add_argument("--rounds", type=int, default=default.rounds)
    run.add_argument("--levels", type=_numbers, default=default.levels, help="concurrency levels, e.g. 1,4,16")
    run.add_argument("--requests", type=_numbers, default=default.requests, help="requests per round for each level")
    run.add_argument("--seed", type=int, default=default.seed)
    run.add_argument("--start-timeout", type=float, default=900)
    run.add_argument("--request-timeout", type=float, default=600)

    table = commands.add_parser("summary", help="markdown table from result files")
    table.add_argument("results", nargs="+", type=Path)
    table.add_argument("--out", type=Path)
    return ap


def _run(args: argparse.Namespace) -> None:
    if not args.model.exists():
        sys.exit(f"no model at {args.model}")
    workload = Workload(args.prompt_tokens, args.output_tokens, args.rounds, args.levels, args.requests, args.seed)
    context = workload.prompt_tokens + workload.output_tokens + 8
    port = args.port or servers.free_port()
    options = {"--threads": args.threads, "--ubatch-size": args.ubatch, "--flash-attn": args.flash_attn}
    tuned = [part for flag, value in options.items() if value is not None for part in (flag, str(value))]
    if tuned and args.server != "llamacpp":
        sys.exit("--threads, --ubatch and --flash-attn are for llama.cpp")
    if args.server == "llamacpp":
        spec = servers.llamacpp(
            args.binary or "llama-server",
            args.model,
            port=port,
            slots=max(workload.levels),
            context=context,
            seed=workload.seed,
            tuned=tuned,
        )
    else:
        quantization = VLLM_QUANTIZATION[args.format]
        spec = servers.vllm(
            args.binary or "vllm",
            args.model,
            port=port,
            context=context,
            quantization=quantization,
            seed=workload.seed,
        )
    log = args.log or Path("runs/serving") / f"{args.out.stem}.log"
    described = bench.describe_model(args.model)
    with servers.Server(spec, log, start_timeout=args.start_timeout) as server:
        result = bench.run(
            server, workload, args.out, weight_format=args.format, model=described,
            request_timeout=args.request_timeout,
        )  # fmt: skip
    print(report.summary([result]))
    if any(not r["ok"] for rounds in result["levels"].values() for x in rounds for r in x["requests"]):
        sys.exit("some requests failed; they are counted in the result file")


def _terminate(number: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + number)  # unwinds the stack, so the server's process group is still stopped


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.action == "fetch":
        for key in args.repos:
            print(models.fetch(key, args.dir))
    elif args.action == "summary":
        table = report.summary([json.loads(path.read_text(encoding="utf-8")) for path in args.results])
        if args.out:
            args.out.write_text(table, encoding="utf-8")
        else:
            print(table, end="")
    else:
        signal.signal(signal.SIGTERM, _terminate)
        try:
            _run(args)
        except servers.ServerError as exc:
            sys.exit(str(exc))
