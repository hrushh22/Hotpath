"""K1: residual add and RMSNorm in one launch.

PyTorch eager starts a kernel for each step and moves the hidden state through GPU memory between them. Here each
program loads one row once, keeps it in registers, and writes the sum and the normalised row.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit  # type: ignore[untyped-decorator]
def _residual_rmsnorm(  # type: ignore[no-untyped-def]
    residual_ptr, hidden_ptr, weight_ptr, total_ptr, normed_ptr, eps, dim, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64) * dim  # 64-bit, so large batches cannot overflow the offset
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    a = tl.load(residual_ptr + row + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(hidden_ptr + row + cols, mask=mask, other=0.0).to(tl.float32)
    total = (a + b).to(total_ptr.dtype.element_ty)
    tl.store(total_ptr + row + cols, total, mask=mask)
    # normalise the rounded sum, because that is the value the model carries forward
    wide = total.to(tl.float32)
    scale = tl.rsqrt(tl.sum(wide * wide, axis=0) / dim + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(normed_ptr + row + cols, (wide * scale * weight).to(normed_ptr.dtype.element_ty), mask=mask)


def residual_rmsnorm(residual: Any, hidden: Any, weight: Any, eps: float = 1e-6) -> tuple[Any, Any]:
    if residual.shape != hidden.shape or residual.dtype != hidden.dtype:
        raise ValueError("residual and hidden must have the same shape and dtype")
    dim = residual.shape[-1]
    if weight.shape != (dim,):
        raise ValueError("weight must have one value per hidden dimension")
    total = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    normed = torch.empty_like(total)
    if total.numel() == 0:
        return total, normed
    # contiguous() copies only when the input has gaps, so ordinary model tensors cost nothing extra
    _residual_rmsnorm[(total.numel() // dim,)](
        residual.contiguous(),
        hidden.contiguous(),
        weight.contiguous(),
        total,
        normed,
        eps,
        dim,
        BLOCK=triton.next_power_of_2(dim),
    )
    return total, normed
