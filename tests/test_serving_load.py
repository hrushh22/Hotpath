import asyncio
import importlib.util
from pathlib import Path
from typing import Any

import pytest

from hotpath.serving import load

FAKE = Path(__file__).parent / "fixtures/serving/fake_server.py"
_spec = importlib.util.spec_from_file_location("serving_fake_server", FAKE)
assert _spec is not None and _spec.loader is not None
fake_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_server)


def body(tokens: int = 5) -> dict[str, Any]:
    return {"prompt": [1, 2, 3], "max_tokens": tokens}


def drive(fake: Any, count: int, concurrency: int, tokens: int = 5, timeout: float = 30) -> tuple[float, list[Any]]:
    async def go() -> tuple[float, list[Any]]:
        server = await asyncio.start_server(fake.handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            return await load.closed_loop("127.0.0.1", port, [body(tokens)] * count, concurrency, timeout=timeout)
        finally:
            server.close()

    return asyncio.run(go())


def test_latencies_match_the_delays() -> None:
    # sleeps never end early, so lower bounds are tight and upper bounds only allow for a busy machine
    fake = fake_server.FakeServer(first_delay=0.2, token_delay=0.05)
    _, [result] = drive(fake, 1, 1, tokens=6)
    assert result.ok, result.error
    assert 0.19 <= result.ttft_s < 0.8
    assert 0.045 <= result.tpot_s < 0.2
    assert result.latency_s >= result.ttft_s + 5 * result.tpot_s - 0.01
    assert (result.prompt_tokens, result.output_tokens, result.cached_tokens, result.chunks) == (3, 6, 0, 6)


def test_token_count_comes_from_usage_not_from_chunks() -> None:
    _, [result] = drive(fake_server.FakeServer(per_chunk=4), 1, 1, tokens=8)
    assert result.ok, result.error
    assert (result.output_tokens, result.chunks) == (8, 2)


@pytest.mark.parametrize("concurrency", [1, 4, 16])
def test_closed_loop_holds_the_concurrency(concurrency: int) -> None:
    fake = fake_server.FakeServer(first_delay=0.1)
    wall, results = drive(fake, 32, concurrency)
    assert all(r.ok for r in results)
    assert fake.peak == concurrency
    assert len(fake.bodies) == 32
    assert wall >= 0.095 * 32 / concurrency  # throughput cannot beat what the delay allows


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("http_error", "HTTP 500: out of memory"),
        ("disconnect", "disconnected mid-stream"),
        ("malformed", "malformed event"),
        ("error_event", "slot failed"),
        ("no_done", "disconnected mid-stream"),
        ("no_usage", "no usage data"),
        ("short", "wrong length"),
    ],
)
def test_bad_responses_are_failures_with_a_reason(mode: str, error: str) -> None:
    _, results = drive(fake_server.FakeServer(mode), 3, 2)
    assert len(results) == 3
    assert all(not r.ok and error in r.error for r in results), [r.error for r in results]


def test_a_stuck_stream_times_out() -> None:
    _, [result] = drive(fake_server.FakeServer("hang"), 1, 1, timeout=0.3)
    assert not result.ok and "timed out" in result.error


def test_no_server_is_a_failure_not_an_exception() -> None:
    result = asyncio.run(load.request("127.0.0.1", 1, body()))
    assert not result.ok and result.error
