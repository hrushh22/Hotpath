"""Command line for the tuner.

python -m hotpath.cli detect
python -m hotpath.cli build
python -m hotpath.cli bench --model model-Q4_K_M.gguf
python -m hotpath.cli recommend --model model-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hotpath.measure import manifest
from hotpath.tuner import build, search, variants
from hotpath.tuner.bench import PLACEMENTS, Config, LlamaBench, Session, make_configs
from hotpath.tuner.detect import detect


class UsageError(Exception):
    pass


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hotpath", description="Tune how llama.cpp is built and run on this machine.")
    commands = ap.add_subparsers(dest="command", required=True)

    commands.add_parser("detect", help="show CPU, memory and GPU")

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--work", type=Path, default=Path("build/tuner"), help="source and builds, kept out of git")
    shared.add_argument("--variants", nargs="+", help="only these variants")

    builder = commands.add_parser("build", parents=[shared], help="compile llama.cpp in several ways")
    builder.add_argument("--jobs", type=_positive, help="parallel compile jobs (default: usable cores)")
    builder.add_argument("--rebuild", action="store_true")
    builder.add_argument("--dry-run", action="store_true", help="print the variants and flags without building")

    factors = argparse.ArgumentParser(add_help=False)
    factors.add_argument("--model", type=Path, nargs="+", required=True, help="GGUF files, one per quantization")
    factors.add_argument("--batch", type=_positive, nargs="+", default=[512, 2048])
    factors.add_argument("--ubatch", type=_positive, nargs="+", default=[128, 512])
    factors.add_argument("--threads", type=_positive, nargs="+", help="default: physical and logical cores")
    factors.add_argument("--flash-attn", nargs="+", choices=["on", "off", "auto"], default=["on", "off"])
    factors.add_argument("--gpu-layers", type=int, nargs="+", default=[-1], help="CUDA builds only; -1 is all")
    factors.add_argument("--prompt", type=_positive, default=512, help="prompt tokens per test")
    factors.add_argument("--gen", type=_positive, default=128, help="generated tokens per test")
    factors.add_argument("--reps", type=_positive, default=1, help="repetitions inside one llama-bench call")
    factors.add_argument("--timeout", type=float, default=900)
    factors.add_argument("--seed", type=int, default=0)
    factors.add_argument("--out", type=Path, default=Path("results/tuner"))
    factors.add_argument("--name", help="result file name (default: the command)")

    bench = commands.add_parser("bench", parents=[shared, factors], help="time every configuration")
    bench.add_argument("--rounds", type=_positive, default=10)
    bench.add_argument("--placement", nargs="+", choices=list(PLACEMENTS), default=[""], help="needs numactl")

    best = commands.add_parser("recommend", parents=[shared, factors], help="search for the fastest configuration")
    best.add_argument("--mode", choices=["halving", "full", "both"], default="halving")
    best.add_argument("--mix-prompt", type=int, help="prompt tokens in your workload (default: --prompt)")
    best.add_argument("--mix-gen", type=int, help="generated tokens in your workload (default: --gen)")
    best.add_argument("--baseline", help="variant to compare against (default: cuda-all, else avx2, else portable)")
    best.add_argument("--finalists", type=_positive, default=4)
    best.add_argument("--full-rounds", type=_positive, default=10)
    best.add_argument("--confirm-rounds", type=_positive, default=20)
    return ap


def _scrub(text: str) -> str:
    """Home directories name the user, and result files are public."""
    home = Path.home()
    return text.replace(str(home), "~") if len(home.parts) > 1 else text  # some containers use "/" as home


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(_scrub(json.dumps(data, indent=1)) + "\n", encoding="utf-8")
    partial.replace(path)


def _digest(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def _plan(wanted: list[str] | None) -> list[variants.Variant]:
    found = variants.plan(detect())
    unknown = set(wanted or []) - {v.name for v in found}
    if unknown:
        raise UsageError(f"unknown variants: {', '.join(sorted(unknown))}")
    return [v for v in found if not wanted or v.name in wanted]


def run_build(args: argparse.Namespace) -> int:
    chosen = _plan(args.variants)
    if args.dry_run:
        for v in chosen:
            flags = " ".join(f"-D{k}={x}" for k, x in v.options.items())
            print(f"{v.name}: {'skipped, ' + v.skip if v.skip else flags}")
        return 0
    jobs = args.jobs or detect()["usable_cores"] or 1
    record = build.build_all(args.work, chosen, jobs=jobs, rebuild=args.rebuild)
    print(f"record: {args.work / build.RECORD}")
    return 1 if any(record["variants"][v.name]["status"] == "failed" for v in chosen) else 0


def _setup(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, bool], LlamaBench, dict[str, Any], list[int]]:
    """Built binaries, model files and the header every result file starts with."""
    record = build.load_record(args.work)
    work = args.work.resolve()
    binaries = {}
    for name, entry in record["variants"].items():
        wanted = not args.variants or name in args.variants
        if wanted and entry["status"] == "built" and (work / entry["binary"]).is_file():
            binaries[name] = work / entry["binary"]
    if not binaries:
        raise UsageError(f"no built llama-bench under {args.work}: run `build` first")
    models = {path.name: path.resolve() for path in args.model}
    if len(models) != len(args.model):
        raise UsageError("model files need different names")
    missing = [name for name, path in models.items() if not path.is_file()]
    if missing:
        raise UsageError(f"model file not found: {', '.join(missing)}")
    machine = detect()
    threads = args.threads or sorted(
        {
            min(n, machine["usable_cores"] or n)
            for n in (machine["physical_cores"], machine["logical_cores"])
            if n is not None
        }
    )
    if not threads:
        raise UsageError("cannot count the cores: pass --threads")
    cuda = {name: record["variants"][name]["options"].get("GGML_CUDA") == "ON" for name in binaries}
    bench = LlamaBench(binaries, models, args.prompt, args.gen, args.reps, args.timeout)
    header = {
        "manifest": {**manifest.collect(args.seed), "arguments": [_scrub(a) for a in sys.argv[1:]]},
        "machine": machine,
        "builds": record,
        "models": {name: _digest(path) for name, path in models.items()},
        "test": {"prompt_tokens": args.prompt, "generated_tokens": args.gen, "reps": args.reps},
    }
    return record, cuda, bench, header, threads


def _configs(args: argparse.Namespace, cuda: dict[str, bool], model: str, threads: list[int]) -> list[Config]:
    found = make_configs(
        cuda,
        model,
        batches=args.batch,
        ubatches=args.ubatch,
        threads=threads,
        flash_attn=args.flash_attn,
        gpu_layers=args.gpu_layers,
        placements=getattr(args, "placement", ("",)),
    )
    if not found:
        raise UsageError("no configurations: every --ubatch is larger than every --batch")
    return found


def run_bench(args: argparse.Namespace) -> int:
    _, cuda, bench, header, threads = _setup(args)
    configs = [c for model in bench.models for c in _configs(args, cuda, model, threads)]
    path = args.out / f"{args.name or 'bench'}.json"

    def save(session: Session) -> None:
        _write(path, {**header, "samples": session.records, "failures": session.failures()})

    session = Session(bench, args.seed, save)
    for i in range(args.rounds):
        done = session.round(configs, "bench")
        print(f"round {i + 1}/{args.rounds}: {len(done)} of {len(configs)} configurations ran", flush=True)
    print(f"samples: {path}")
    return 0 if any("error" not in r for r in session.records) else 1


def describe(model: str, report: dict[str, Any]) -> str:
    lines = [f"{model}: {report['configurations']} configurations"]
    if report["winner"] is None:
        return "\n".join(lines + [f"  no recommendation: {p}" for p in report["problems"]])
    lines.append(f"  winner: {Config(**report['winner']).label}")
    lines.append(f"  predicted time for the workload: {report['winner_seconds']:.3f} s")
    for key, what, config in (
        ("against_baseline", "against", Config(**report["baseline"]).label),
        ("against_baseline_same_settings", "against", f"{report['baseline']['variant']} with the winner's settings"),
    ):
        r = report[key]
        if r:
            lines.append(f"  {r['speedup']:.2f}x [95% {r['low']:.2f}, {r['high']:.2f}] {what} {config}")
    tied = report["tied"]
    lines.append(f"  statistically tied with the winner: {len(tied) or 'none'}")
    lines += [f"    {Config(**c).label}" for c in tied]
    for other in report["finalists"]:
        if other["verdict"] == "faster":
            lines.append(f"  note: faster than the winner on the new rounds: {Config(**other['config']).label}")
    if comparison := report.get("search_comparison"):
        lines.append(
            f"  halving used {comparison['halving']['seconds']:.0f} s, full search "
            f"{comparison['full']['seconds']:.0f} s; same pick: {'yes' if comparison['same_pick'] else 'no'}"
        )
        if gap := comparison["gap"]:
            lines.append(f"  full search's pick is {gap['full_pick_speedup_over_halving_pick']:.3f}x halving's pick")
    lines += [f"  problem: {p}" for p in report["problems"]]
    return "\n".join(lines)


def run_recommend(args: argparse.Namespace) -> int:
    _, cuda, bench, header, threads = _setup(args)
    # avx2 is what llama.cpp itself builds for x86 without GGML_NATIVE; portable has every CPU feature off there
    baseline_name = args.baseline or next((n for n in ("cuda-all", "avx2", "portable") if n in cuda), None)
    if baseline_name not in cuda:
        raise UsageError(f"baseline variant {baseline_name or 'portable'} is not built")
    workload = search.Workload(
        args.prompt if args.mix_prompt is None else args.mix_prompt,
        args.gen if args.mix_gen is None else args.mix_gen,
        args.prompt,
        args.gen,
    )
    machine = header["machine"]
    path = args.out / f"{args.name or 'recommend'}.json"
    reports: dict[str, Any] = {}
    status = 0
    # one search per model file: a smaller quantization is faster but answers differently, so they never compete
    for model in bench.models:
        configs = _configs(args, cuda, model, threads)
        # llama.cpp's own default settings, on the build a user would get without tuning
        default_threads = machine["physical_cores"] or threads[0]
        baseline = Config(baseline_name, model, 2048, 512, default_threads, "auto", -1 if cuda[baseline_name] else 0)

        def save(session: Session, model: str = model) -> None:
            partial = {"samples": session.records, "failures": session.failures()}
            _write(path, {**header, "models_done": reports, "running": {model: partial}})

        session = Session(bench, args.seed, save)
        report = search.recommend(
            session,
            configs,
            baseline,
            workload,
            mode=args.mode,
            finalists=args.finalists,
            full_rounds=args.full_rounds,
            confirm_rounds=args.confirm_rounds,
        )
        reports[model] = {**report, "samples": session.records, "failures": session.failures()}
        _write(path, {**header, "models_done": reports})
        print(describe(model, report), flush=True)
        status = status or int(report["winner"] is None)
    print(f"report: {path}")
    return status


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "detect":
            print(json.dumps(detect(), indent=1))
            return 0
        if args.command == "build":
            return run_build(args)
        if args.command == "bench":
            return run_bench(args)
        return run_recommend(args)
    except (UsageError, build.BuildError, ValueError) as exc:
        print(f"hotpath: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
