"""K2: multiply by a matrix of 4-bit weights without unpacking it to memory first.

Format: symmetric, one fp16 scale per group of weights along each row. A weight is stored as an unsigned value 0-15
and means (value - 8) * scale. Byte j of a row holds weight 2j in its low half and weight 2j + 1 in its high half.

Three code paths:
- "row": one input row at a time. When a model generates text it multiplies by a single row, and then almost all the
  time goes into reading weights. Reading a quarter of the bytes is the whole gain.
- "expand": many rows, for reading a prompt, where arithmetic dominates. One pass unpacks the matrix into a temporary
  one, and PyTorch multiplies by it, because its library can use the GPU's matrix units (tensor cores).
- "block": many rows through tl.dot, without a temporary matrix. Triton 3.9 does not use tensor cores on GPUs before
  compute capability 8.0, which makes this path far too slow on a T4. It is kept for the comparison only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

ROW_BLOCK = 64  # from results/kernels/tuning_t4.json
BLOCK_ROWS, BLOCK_COLS = 16, 32  # from the same file
EXPAND_GROUPS = 4  # from results/kernels/tuning_expand_t4.json


@dataclass(frozen=True)
class W4:
    """A [out, in] weight matrix in 4 bits."""

    packed: Any  # uint8 [out, in / 2]
    scale: Any  # fp16 [out, in / group]
    group: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.packed.shape[0], self.packed.shape[1] * 2


def quantize(weight: Any, group: int = 128) -> W4:
    """Round-to-nearest quantization. Enough to test speed and arithmetic; it is not tuned for model quality."""
    out, width = weight.shape
    if group < 2 or group & (group - 1):
        raise ValueError("group must be a power of two")
    if width % group:
        raise ValueError(f"input width {width} is not a multiple of the group size {group}")
    grouped = weight.float().reshape(out, width // group, group)
    # the scale is rounded to fp16 first, so that the stored values are the best ones for the stored scale
    scale = (grouped.abs().amax(-1) / 7).clamp(min=2**-14).half()
    values = (grouped / scale.float()[..., None]).round().clamp(-8, 7).add(8).to(torch.uint8).reshape(out, width)
    return W4(values[:, ::2] | (values[:, 1::2] << 4), scale, group)


def dequantize(weight: W4, dtype: Any) -> Any:
    out, width = weight.shape
    values = torch.stack((weight.packed & 0xF, weight.packed >> 4), dim=-1).reshape(out, -1, weight.group)
    return ((values.to(dtype) - 8) * weight.scale.to(dtype)[..., None]).reshape(out, width)


def reference(x: Any, weight: W4) -> Any:
    """The plain PyTorch version: unpack the whole matrix, then multiply."""
    return torch.nn.functional.linear(x, dequantize(weight, x.dtype))


@triton.jit  # type: ignore[untyped-decorator]
def _row(  # type: ignore[no-untyped-def]
    x_ptr, w_ptr, scale_ptr, out_ptr, width, n_out, GROUPS: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    outs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = outs < n_out
    pairs = tl.arange(0, HALF)
    x_row = x_ptr + row * width
    w_rows = w_ptr + outs[:, None] * (GROUPS * HALF) + pairs[None, :]
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for g in range(0, GROUPS):
        x_group = x_row + g * (2 * HALF) + 2 * pairs
        low_x = tl.load(x_group).to(tl.float32)
        high_x = tl.load(x_group + 1).to(tl.float32)
        packed = tl.load(w_rows + g * HALF, mask=mask[:, None], other=0x88)  # two zeros
        low = (packed & 0xF).to(tl.float32) - 8.0
        high = (packed >> 4).to(tl.float32) - 8.0
        part = tl.sum(low * low_x[None, :] + high * high_x[None, :], axis=1)
        # the scale is shared by the group, so it is applied once to the sum instead of to every weight
        total += part * tl.load(scale_ptr + outs * GROUPS + g, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * n_out + outs, total.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _block(  # type: ignore[no-untyped-def]
    x_ptr,
    w_ptr,
    scale_ptr,
    out_ptr,
    width,
    n_rows,
    n_out,
    GROUPS: tl.constexpr,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    outs = tl.program_id(1).to(tl.int64) * COLS + tl.arange(0, COLS)
    row_mask, out_mask = rows < n_rows, outs < n_out
    pairs, cols = tl.arange(0, HALF), tl.arange(0, 2 * HALF)
    x_block = x_ptr + rows[:, None] * width + cols[None, :]
    w_rows = w_ptr + outs[:, None] * (GROUPS * HALF) + pairs[None, :]
    total = tl.zeros([ROWS, COLS], dtype=tl.float32)
    for g in range(0, GROUPS):
        x = tl.load(x_block + g * (2 * HALF), mask=row_mask[:, None], other=0.0)
        packed = tl.load(w_rows + g * HALF, mask=out_mask[:, None], other=0x88)  # two zeros
        values = tl.join((packed & 0xF).to(x.dtype) - 8, (packed >> 4).to(x.dtype) - 8)
        part = tl.dot(x, tl.trans(tl.reshape(values, (COLS, 2 * HALF))))
        scale = tl.load(scale_ptr + outs * GROUPS + g, mask=out_mask, other=0.0).to(tl.float32)
        total += part * scale[None, :]
    out = out_ptr + rows[:, None] * n_out + outs[None, :]
    tl.store(out, total.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & out_mask[None, :])


@triton.jit  # type: ignore[untyped-decorator]
def _expand(  # type: ignore[no-untyped-def]
    w_ptr, scale_ptr, out_ptr, n_groups, HALF: tl.constexpr, BLOCK: tl.constexpr
):
    groups = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = groups < n_groups
    pairs, cols = tl.arange(0, HALF), tl.arange(0, 2 * HALF)
    dtype = out_ptr.dtype.element_ty
    packed = tl.load(w_ptr + groups[:, None] * HALF + pairs[None, :], mask=mask[:, None], other=0x88)
    scale = tl.load(scale_ptr + groups, mask=mask, other=0.0).to(tl.float32)
    values = tl.join((packed & 0xF).to(tl.float32) - 8.0, (packed >> 4).to(tl.float32) - 8.0)
    weights = tl.reshape(values, (BLOCK, 2 * HALF)) * scale[:, None]
    tl.store(out_ptr + groups[:, None] * (2 * HALF) + cols[None, :], weights.to(dtype), mask=mask[:, None])


def expand(weight: W4, dtype: Any, block: int = EXPAND_GROUPS) -> Any:
    """The unpacked matrix, written in one pass. Each weight is exact in fp32 and rounded once, to dtype."""
    out = torch.empty(weight.shape, dtype=dtype, device=weight.packed.device)
    groups = weight.scale.numel()
    _expand[(triton.cdiv(groups, block),)](
        weight.packed, weight.scale, out, groups, HALF=weight.group // 2, BLOCK=block
    )
    return out


def linear(
    x: Any,
    weight: W4,
    path: str | None = None,
    *,
    row_block: int = ROW_BLOCK,
    block_rows: int = BLOCK_ROWS,
    block_cols: int = BLOCK_COLS,
    expand_groups: int = EXPAND_GROUPS,
) -> Any:
    """x @ weight.T, like torch.nn.functional.linear. By default one row uses "row" and more rows use "expand"."""
    n_out, width = weight.shape
    if x.shape[-1] != width:
        raise ValueError(f"input width {x.shape[-1]} does not match the weight width {width}")
    if path is None:
        path = "row" if x.numel() == width else "expand"
    if path not in ("row", "expand", "block"):
        raise ValueError(f"unknown path {path}")
    if path == "expand" and x.numel():
        return torch.nn.functional.linear(x, expand(weight, x.dtype, expand_groups))
    out = torch.empty((*x.shape[:-1], n_out), dtype=x.dtype, device=x.device)
    if out.numel() == 0:
        return out
    rows = x.numel() // width
    pointers = (x.contiguous(), weight.packed, weight.scale, out)
    shape = {"GROUPS": width // weight.group, "HALF": weight.group // 2}
    if path == "row":
        _row[(rows, triton.cdiv(n_out, row_block))](*pointers, width, n_out, **shape, BLOCK=row_block)
    else:
        grid = (triton.cdiv(rows, block_rows), triton.cdiv(n_out, block_cols))
        _block[grid](*pointers, width, rows, n_out, **shape, ROWS=block_rows, COLS=block_cols)
    return out
