"""Put the kernels inside Qwen3-1.7B and measure the whole model, following evals/preregistration.md (Q2).

    python -m hotpath.kernels.model --model /tmp/models/base --out results/kernels --name model_t4

Variants:
- original: the transformers model in fp16
- fused: the same weights, with K1 and K3 in every layer
- w4: every layer's linear maps in 4 bits through K2, plus K1 and K3
- w4 simulated: the same 4-bit weights unpacked to fp16. Not timed. It is what the w4 output is checked against,
  because rounding the weights changes the answers whatever kernel is used.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import types
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hotpath.kernels.bench import REPEATS, verdict
from hotpath.measure import manifest
from hotpath.measure.stats import speedup

MARK = "HOTPATH_MODEL "
PROMPT_TOKENS, DECODE_START, DECODE_STEPS, ROUNDS = 512, 128, 32, 30
VARIANTS = ("fused", "w4")
TEXT = (
    "The harbour was quiet before sunrise. Two fishing boats moved slowly past the lighthouse, and a man on the pier "
    "counted the crates that had arrived during the night. There were forty-one of them, although the list said "
    "thirty-nine. He checked the numbers again, wrote a short note to the office, and walked back to the warehouse. "
    "Inside, the machines were already running. A computer can add these numbers in less than a microsecond, but "
    "somebody still has to decide which list is wrong. "
)


def share_weights(model: Any) -> Any:
    """A copy with its own modules but the same tensors, so that it can be patched without using more memory."""
    tensors = [*model.parameters(), *model.buffers()]
    return copy.deepcopy(model, {id(t): t for t in tensors})


def _layer_forward(self: Any, hidden_states: Any, **kwargs: Any) -> Any:
    from hotpath.kernels.rmsnorm import residual_rmsnorm

    attended, _ = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **kwargs)
    norm = self.post_attention_layernorm
    total, normed = residual_rmsnorm(hidden_states, attended, norm.weight, norm.variance_epsilon)
    return total + self.mlp(normed)


def _mlp_forward(self: Any, x: Any) -> Any:
    from hotpath.kernels.swiglu import swiglu_gate

    return self.down_proj(swiglu_gate(self.gate_proj(x), self.up_proj(x)))


def fuse(model: Any) -> Any:
    for layer in model.model.layers:
        layer.forward = types.MethodType(_layer_forward, layer)
        layer.mlp.forward = types.MethodType(_mlp_forward, layer.mlp)
    return model


def use_w4(model: Any, *, simulated: bool) -> Any:
    """Replace every linear map inside the layers. The embedding and output head stay in fp16."""
    import torch

    from hotpath.kernels.w4 import dequantize, linear, quantize

    class W4Linear(torch.nn.Module):  # type: ignore[misc]
        def __init__(self, weight: Any) -> None:
            super().__init__()
            self.weight = weight

        def forward(self, x: Any) -> Any:
            # one row while generating, many rows while reading the prompt
            return linear(x, self.weight, "row" if x.numel() == x.shape[-1] else "block")

    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if not isinstance(child, torch.nn.Linear):
                    continue
                if child.bias is not None:
                    raise ValueError(f"{name} has a bias, which K2 does not support")
                weight = quantize(child.weight)
                if simulated:
                    child.weight = torch.nn.Parameter(dequantize(weight, torch.float32).half(), requires_grad=False)
                else:
                    setattr(parent, name, W4Linear(weight))
    return model


def compare_outputs(expected: Any, actual: Any) -> dict[str, Any]:
    """How far two sets of logits are apart, one row per position in the text."""
    p, q = expected.float().log_softmax(-1), actual.float().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    agreement = (expected.argmax(-1) == actual.argmax(-1)).float().mean().item()
    result = {"same_top_token": agreement, "mean_kl": kl.mean().item(), "max_kl": kl.max().item()}
    finite = bool(expected.isfinite().all() and actual.isfinite().all())
    return {"ok": finite and agreement >= 0.99 and result["mean_kl"] < 1e-3, "finite": finite, **result}


def one_repeat(path: Path, seed: int, *, device: str = "cuda", rounds: int = ROUNDS) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from hotpath.measure.timing import CpuClock, CudaClock, measure

    clock = CudaClock() if device == "cuda" else CpuClock()  # the CPU is only for testing this function

    ids = AutoTokenizer.from_pretrained(path, local_files_only=True)(TEXT)["input_ids"]
    ids = (ids * (PROMPT_TOKENS // len(ids) + 1))[:PROMPT_TOKENS]
    prompt = torch.tensor([ids], device=device)
    original = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, local_files_only=True)
    original = original.to(device).eval()
    with torch.inference_mode():
        models = {
            "original": original,
            "fused": fuse(share_weights(original)),
            "w4": fuse(use_w4(share_weights(original), simulated=False)),
        }
        logits = {name: model(prompt).logits[0] for name, model in models.items()}
        simulated = use_w4(share_weights(original), simulated=True)
        outputs = {
            "fused": compare_outputs(logits["original"], logits["fused"]),
            "w4": compare_outputs(simulated(prompt).logits[0], logits["w4"]),
            "4-bit weights against fp16": compare_outputs(logits["original"], logits["w4"]),
        }
        # w4 reads prompts through another code path than it generates with, so generation is checked as well
        steps = prompt[0, DECODE_START : DECODE_START + DECODE_STEPS]

        def decode(model: Any, cache: Any) -> list[Any]:
            """Feed known tokens one by one, so that every variant does exactly the same work."""
            out = [model(token.view(1, 1), past_key_values=cache, use_cache=True).logits[0, -1] for token in steps]
            cache.crop(-len(steps))  # negative: how many tokens to take off the end
            return out

        def start(model: Any) -> Any:
            cache = DynamicCache(config=model.config)
            model(prompt[:, :DECODE_START], past_key_values=cache, use_cache=True, logits_to_keep=1)
            return cache

        outputs["w4 generating"] = compare_outputs(
            torch.stack(decode(simulated, start(simulated))), torch.stack(decode(models["w4"], start(models["w4"])))
        )
        del simulated, logits
        torch.cuda.empty_cache()

        def reading(model: Any) -> Callable[[], Any]:
            return lambda: model(prompt, use_cache=False, logits_to_keep=1)

        def generating(model: Any) -> Callable[[], Any]:
            cache = start(model)
            return lambda: decode(model, cache)

        times = {
            "read prompt": measure({n: reading(m) for n, m in models.items()}, clock, rounds=rounds, seed=seed),
            "generate": measure({n: generating(m) for n, m in models.items()}, clock, rounds=rounds, seed=seed),
        }
    return {"outputs": outputs, "seconds": times}


def summarise(repeats: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Speed is reported as invalid when the output check failed in any repeat."""
    out: dict[str, Any] = {}
    for variant in VARIANTS:
        checks = [name for name in repeats[0]["outputs"] if name.split()[0] == variant]
        valid = all(r["outputs"][name]["ok"] for r in repeats for name in checks)
        for phase in repeats[0]["seconds"]:
            seconds = [r["seconds"][phase] for r in repeats]
            ratios = [speedup(s["original"], s[variant], seed=i) for i, s in enumerate(seconds)]
            out[f"{variant}, {phase}"] = {
                "verdict": verdict(ratios) if valid else "invalid: output changed",
                "repeats": [{"speedup": r.speedup, "low": r.low, "high": r.high} for r in ratios],
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.repeat is not None:
        print(MARK + json.dumps(one_repeat(args.model, args.repeat)), flush=True)
        return
    repeats = []
    for repeat in range(REPEATS):
        command = [sys.executable, "-m", "hotpath.kernels.model", "--model", str(args.model), "--out", str(args.out)]
        command += ["--name", args.name, "--repeat", str(repeat)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        found = [line for line in done.stdout.splitlines() if line.startswith(MARK)]
        if done.returncode != 0 or not found:
            sys.exit(f"repeat {repeat} failed: {done.stderr[-3000:]}")
        repeats.append(json.loads(found[0].removeprefix(MARK)))
        print(f"repeat {repeat + 1}/{REPEATS}: {json.dumps(repeats[-1]['outputs'])}", flush=True)
    summary = summarise(repeats)
    print(json.dumps(summary, indent=1), flush=True)
    shape = {"prompt_tokens": PROMPT_TOKENS, "decode_start": DECODE_START, "decode_steps": DECODE_STEPS}
    report = {"manifest": manifest.collect(), "workload": shape, "summary": summary, "repeats": repeats}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
