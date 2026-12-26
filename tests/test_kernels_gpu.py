"""Kernel correctness on a GPU, against a float64 calculation. Skipped where there is no GPU, such as in CI.

Tolerance: fp16 and bf16 results are computed in fp32 and rounded once, so they may be off by half a unit in the last
place, plus a little for the fp32 steps before it. fp32 results also carry the rounding of the row sum.
"""

from typing import Any

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from hotpath.kernels.rmsnorm import residual_rmsnorm  # noqa: E402
from hotpath.kernels.swiglu import swiglu_gate  # noqa: E402
from hotpath.kernels.w4 import dequantize, expand, linear, quantize, reference  # noqa: E402

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def assert_close(actual: Any, exact: Any) -> None:
    info = torch.finfo(actual.dtype)
    relative = 16 * info.eps if actual.dtype == torch.float32 else 0.51 * info.eps
    allowed = relative * exact.abs() + info.smallest_normal * info.eps  # the second term covers tiny values
    error = (actual.double() - exact).abs()
    worst = (error / allowed).max().item()
    assert worst <= 1, f"error is {worst:.2f} times the tolerance"


def random(*shape: int, dtype: Any, seed: int, scale: float = 1.0) -> Any:
    rng = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=rng) * scale).to(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (2, 5, 1023), (2, 5, 1024), (2, 5, 1025), (1, 16, 2048), (4, 4096)])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 100.0])
def test_residual_rmsnorm(shape: tuple[int, ...], dtype: Any, scale: float) -> None:
    residual, hidden = (random(*shape, dtype=dtype, seed=s, scale=scale) for s in (0, 1))
    weight = random(shape[-1], dtype=dtype, seed=2)
    total, normed = residual_rmsnorm(residual, hidden, weight)
    assert torch.equal(total, residual + hidden)
    wide = total.double()
    assert_close(normed, wide * (wide.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * weight.double())


def test_residual_rmsnorm_of_zeros_is_zero() -> None:
    zeros = torch.zeros(2, 64, device="cuda", dtype=torch.float16)
    total, normed = residual_rmsnorm(zeros, zeros, torch.ones(64, device="cuda", dtype=torch.float16))
    assert not total.any() and not normed.any()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 1023, 1024, 1025, 98_432])
def test_swiglu_gate(n: int, dtype: Any) -> None:
    gate, up = random(n, dtype=dtype, seed=0, scale=4.0), random(n, dtype=dtype, seed=1)
    exact = gate.double() * torch.sigmoid(gate.double()) * up.double()
    assert_close(swiglu_gate(gate, up), exact)


def test_swiglu_gate_at_extreme_inputs() -> None:
    gate = torch.tensor([-60000.0, -200.0, 0.0, 200.0, 60000.0], device="cuda", dtype=torch.float16)
    out = swiglu_gate(gate, torch.ones_like(gate))
    assert torch.equal(out, gate.clamp(min=0))


def test_inputs_with_gaps_and_transposes() -> None:
    a, b = (random(64, 96, dtype=torch.float16, seed=s) for s in (0, 1))
    weight = random(32, dtype=torch.float16, seed=2)
    for x, y in ((a[:, ::3], b[:, ::3]), (a[:32].T, b[:32].T)):
        for got, want in zip(
            residual_rmsnorm(x, y, weight), residual_rmsnorm(x.clone(), y.clone(), weight), strict=True
        ):
            assert torch.equal(got, want)
        assert torch.equal(swiglu_gate(x, y), swiglu_gate(x.contiguous(), y.contiguous()))


def test_mismatched_inputs_are_refused() -> None:
    x = torch.zeros(2, 8, device="cuda")
    with pytest.raises(ValueError):
        residual_rmsnorm(x, x[:1], x[0])
    with pytest.raises(ValueError):
        residual_rmsnorm(x, x, x[0, :4])
    with pytest.raises(ValueError):
        swiglu_gate(x, x.half())


def test_w4_format_round_trips() -> None:
    values = torch.arange(-8, 8, device="cuda").repeat(3, 16).float()  # every value a weight can take
    packed = quantize(values * 0.5, group=128)
    assert packed.shape == (3, 256)
    assert (dequantize(packed, torch.float64) - values.double() * 0.5).abs().max() <= packed.scale.max() / 2 + 1e-6
    # weights that are exactly representable come back unchanged
    exact = values.clamp(-7, 7) * 0.25
    assert torch.equal(dequantize(quantize(exact, group=128), torch.float32), exact)


@pytest.mark.parametrize("path", ["row", "block"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize(("rows", "width", "out"), [(1, 128, 1), (1, 2048, 6144), (3, 256, 33), (33, 1024, 65)])
def test_w4_linear(path: str, dtype: Any, group: int, rows: int, width: int, out: int) -> None:
    weight = quantize(random(out, width, dtype=torch.float32, seed=0, scale=0.05), group)
    x = random(rows, width, dtype=dtype, seed=1)
    exact_weight = dequantize(weight, torch.float64)
    exact = x.double() @ exact_weight.T
    # one rounding to the output type, plus fp32 summation error, which grows with the size of the terms
    terms = x.double().abs() @ exact_weight.abs().T
    allowed = 0.51 * torch.finfo(dtype).eps * exact.abs() + 64 * torch.finfo(torch.float32).eps * terms
    worst = ((linear(x, weight, path).double() - exact).abs() / allowed).max().item()
    assert worst <= 1, f"error is {worst:.2f} times the tolerance"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("block", [1, 4, 16])
@pytest.mark.parametrize(("width", "out"), [(128, 1), (256, 33), (2048, 6144)])
def test_w4_expand_is_exactly_the_unpacked_matrix(dtype: Any, group: int, block: int, width: int, out: int) -> None:
    weight = quantize(random(out, width, dtype=torch.float32, seed=0, scale=0.05), group)
    assert torch.equal(expand(weight, dtype, block), dequantize(weight, torch.float32).to(dtype))


def test_w4_linear_keeps_batch_shape_and_matches_the_reference() -> None:
    weight = quantize(random(96, 256, dtype=torch.float32, seed=0, scale=0.05))
    x = random(2, 5, 256, dtype=torch.float32, seed=1)
    for path in (None, "row", "expand", "block"):
        out = linear(x, weight, path)
        assert out.shape == (2, 5, 96)
        assert torch.allclose(out, reference(x, weight), rtol=1e-3, atol=1e-4)


def test_w4_refuses_bad_shapes() -> None:
    with pytest.raises(ValueError):
        quantize(torch.zeros(4, 100, device="cuda"))
    with pytest.raises(ValueError):
        linear(torch.zeros(1, 64, device="cuda"), quantize(torch.ones(4, 128, device="cuda")))
