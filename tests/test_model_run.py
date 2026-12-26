"""The whole-model benchmark on a CPU, with a tiny random Qwen3 and PyTorch stand-ins for the kernels.

It checks the patching, the cache handling and the output checks, not speed. It needs PyTorch, transformers, Triton
and the Qwen3 tokenizer files (HOTPATH_TOKENIZER), so it runs in the `rehearsal` job and is skipped elsewhere.
"""

import os
import shutil
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("triton")
TOKENIZER = os.environ.get("HOTPATH_TOKENIZER")
if not TOKENIZER:
    pytest.skip("needs HOTPATH_TOKENIZER", allow_module_level=True)

from hotpath.kernels import model, reference, rmsnorm, swiglu, w4  # noqa: E402


@pytest.fixture
def tiny(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=151_936,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
    )
    transformers.Qwen3ForCausalLM(config).half().save_pretrained(tmp_path)
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(Path(str(TOKENIZER)) / name, tmp_path / name)
    return tmp_path


def test_every_variant_runs_and_keeps_the_output(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"norm": 0, "gate": 0, "one row": 0, "many rows": 0}

    def norm(*args: Any) -> Any:
        calls["norm"] += 1
        return reference.residual_rmsnorm(*args)

    def gate(*args: Any) -> Any:
        calls["gate"] += 1
        return reference.swiglu_gate(*args)

    def linear(x: Any, weight: Any) -> Any:
        calls["one row" if x.numel() == x.shape[-1] else "many rows"] += 1
        return w4.reference(x, weight)

    monkeypatch.setattr(rmsnorm, "residual_rmsnorm", norm)
    monkeypatch.setattr(swiglu, "swiglu_gate", gate)
    monkeypatch.setattr(w4, "linear", linear)
    out = model.one_repeat(tiny, 0, device="cpu", rounds=10)
    assert all(calls.values()), calls  # each kernel was really used, K2 through both of its paths
    for name in ("fused", "w4", "w4 generating"):
        assert out["outputs"][name]["ok"], (name, out["outputs"][name])
    assert set(model.summarise([out] * 3)) == {
        "fused, read prompt",
        "fused, generate",
        "w4, read prompt",
        "w4, generate",
    }
