"""Plain PyTorch versions of what the kernels do. These are the baselines, eager or through `torch.compile`.

They follow the Qwen3 model code in transformers 5.20.2, including where it rounds to the input dtype.
"""

from __future__ import annotations

from typing import Any

import torch


def residual_rmsnorm(residual: Any, hidden: Any, weight: Any, eps: float = 1e-6) -> tuple[Any, Any]:
    """Add the residual, then normalise the sum for the next block. Both results are needed."""
    total = residual + hidden
    wide = total.to(torch.float32)
    wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
    return total, weight * wide.to(total.dtype)


def swiglu_gate(gate: Any, up: Any) -> Any:
    return torch.nn.functional.silu(gate) * up
