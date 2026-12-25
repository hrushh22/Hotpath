"""Pinned official model files from the Qwen organisation on Hugging Face (Apache-2.0), fetched without a token.

Qwen publishes no 4-bit files and no fp16 GGUF for Qwen3-1.7B (checked 2026-12-23). Those are made from the official
checkpoint: llama.cpp's own converter and llama-quantize (Q4_K_M), and vLLM's bitsandbytes quantization at load time.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HUB = "https://huggingface.co"


@dataclass(frozen=True)
class Repo:
    name: str
    revision: str
    # file name -> hash: 64 hex digits are the SHA-256 of an LFS file, 40 are a git blob id
    files: dict[str, str]


_TOKENIZER = {
    "merges.txt": "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "417d038a63fa3de29cfde265caedae14d1a58d92",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
    "generation_config.json": "20a8a9156fc8c3f25295ca067f61fdf120d517c5",
}

REPOS = {
    "base": Repo(
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        {
            **_TOKENIZER,
            "LICENSE": "6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
            "config.json": "044a86ecf7cb32238f3fae4184e55d354787edec",
            "model.safetensors.index.json": "986d7db875b47d21f68530f6baac038f1b297b39",
            "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
            "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
        },
    ),
    "gguf-q8": Repo(
        "Qwen/Qwen3-1.7B-GGUF",
        "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        {"Qwen3-1.7B-Q8_0.gguf": "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"},
    ),
    "gguf-8b": Repo(
        "Qwen/Qwen3-8B-GGUF",
        "7c41481f57cb95916b40956ab2f0b139b296d974",
        {
            "Qwen3-8B-Q4_K_M.gguf": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
            "Qwen3-8B-Q8_0.gguf": "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6",
        },
    ),
    "gptq-int8": Repo(
        "Qwen/Qwen3-1.7B-GPTQ-Int8",
        "382fed3fa21d1a7e837b42a500564a0c4be4f060",
        {
            **_TOKENIZER,
            "LICENSE": "6f9739bb281a3d2ade8fb5f6dd6dde597a739c80",
            "config.json": "47d70e560ce484cbefe3206b1659bc85686ba495",
            "model.safetensors": "13962516ec9310cb28cccc5e52336d1684ce509689f3a8b610077ecdf59bc350",
        },
    ),
}


def matches(path: Path, expected: str) -> bool:
    git_header = f"blob {path.stat().st_size}\0".encode()
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(git_header)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch(key: str, root: Path, *, hub: str = HUB) -> Path:
    """Download a pinned repo into root/<key> and check every file. Files already there and correct are kept."""
    repo = REPOS[key]
    folder = root / key
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in repo.files.items():
        target = folder / name
        if target.exists() and matches(target, expected):
            continue
        part = folder / (name + ".part")
        urllib.request.urlretrieve(f"{hub}/{repo.name}/resolve/{repo.revision}/{name}", part)
        if not matches(part, expected):
            part.unlink()
            raise RuntimeError(f"{repo.name}/{name} does not match its pinned hash")
        os.replace(part, target)
        print(f"fetched {repo.name}/{name}", flush=True)
    return folder
