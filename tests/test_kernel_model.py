from typing import Any

from hotpath.kernels.model import summarise


def repeat(ok: bool = True) -> dict[str, Any]:
    seconds = {"original": [2.0] * 30, "fused": [1.0] * 30, "w4": [2.0] * 30}
    checks = {"fused": {"ok": ok}, "w4": {"ok": True}, "w4 generating": {"ok": True}}
    # rounding weights to 4 bits is allowed to change the answers, so this row must not decide anything
    return {"outputs": {**checks, "4-bit weights against fp16": {"ok": False}}, "seconds": {"generate": seconds}}


def test_speedup_counts_when_the_output_is_unchanged() -> None:
    out = summarise([repeat()] * 3)
    assert out["fused, generate"]["verdict"] == "faster"
    assert out["w4, generate"]["verdict"] == "no clear difference"


def test_one_failed_output_check_voids_the_speedup() -> None:
    out = summarise([repeat(), repeat(ok=False), repeat()])
    assert out["fused, generate"]["verdict"].startswith("invalid")
    assert out["w4, generate"]["verdict"] == "no clear difference"
