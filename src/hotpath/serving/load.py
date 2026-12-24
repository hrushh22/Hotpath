"""Closed-loop load on an OpenAI-compatible streaming completions endpoint, with the standard library only.

A request only counts as successful if the whole stream arrived, ended with [DONE], and the server's own usage data
reports exactly the prompt and output lengths asked for. Everything else is returned as a failure with its reason.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

PATH = "/v1/completions"


class StreamError(Exception):
    """The server answered, but not with a complete and well-formed stream."""


@dataclass
class Result:
    ok: bool = False
    error: str | None = None
    ttft_s: float | None = None
    tpot_s: float | None = None  # mean time per output token after the first
    max_gap_s: float | None = None  # longest pause between two chunks, to show stalls
    latency_s: float = 0.0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    chunks: int = 0


async def _body(reader: asyncio.StreamReader, headers: Mapping[str, str]) -> AsyncIterator[bytes]:
    """The response body as it arrives, undoing chunked transfer encoding."""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            line = await reader.readline()
            try:
                size = int(line.split(b";")[0], 16)
            except ValueError:
                raise StreamError("disconnected mid-stream" if not line else "bad chunk size") from None
            if size == 0:
                return
            yield (await reader.readexactly(size + 2))[:-2]
    elif "content-length" in headers:
        yield await reader.readexactly(int(headers["content-length"]))
    else:
        while data := await reader.read(65536):
            yield data


async def _head(reader: asyncio.StreamReader) -> tuple[int, dict[str, str]]:
    status_line = (await reader.readline()).decode("latin-1").split()
    if len(status_line) < 2 or not status_line[1].isdigit():
        raise StreamError("no HTTP response")
    headers = {}
    while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
        name, _, value = line.decode("latin-1").partition(":")
        headers[name.strip().lower()] = value.strip()
    return int(status_line[1]), headers


async def _consume(reader: asyncio.StreamReader, start: float, result: Result) -> None:
    status, headers = await _head(reader)
    if status != 200:
        text = b""
        async for data in _body(reader, headers):
            text += data
            if len(text) > 300:
                break
        raise StreamError(f"HTTP {status}: {text[:300].decode(errors='replace')}")
    buffer = b""
    first = last = None
    usage: dict[str, Any] | None = None
    done = False
    async for data in _body(reader, headers):
        now = time.perf_counter()
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            line = line.strip()
            if line.startswith(b"error:"):
                raise StreamError(f"server error: {line[:300].decode(errors='replace')}")
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                continue
            try:
                event = json.loads(payload)
                if "error" in event:
                    raise StreamError(f"server error: {json.dumps(event['error'])[:300]}")
                usage = event.get("usage") or usage
                has_choice = bool(event.get("choices"))
            except (ValueError, TypeError, AttributeError):
                raise StreamError("malformed event in stream") from None
            if has_choice:
                result.chunks += 1
                if first is None:
                    first = now
                    result.ttft_s = now - start
                else:
                    result.max_gap_s = max(result.max_gap_s or 0.0, now - last)  # type: ignore[operator]
                last = now
    if not done:
        raise StreamError("disconnected mid-stream")
    if first is None or last is None:
        raise StreamError("stream had no tokens")
    if not usage or not isinstance(usage.get("completion_tokens"), int):
        raise StreamError("no usage data from server")
    result.prompt_tokens = usage.get("prompt_tokens")
    result.output_tokens = usage["completion_tokens"]
    result.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if result.output_tokens > 1:
        result.tpot_s = (last - first) / (result.output_tokens - 1)


async def request(host: str, port: int, body: Mapping[str, Any], *, timeout: float = 600) -> Result:
    """Send one completion request and time its stream. Never raises for a failed request."""
    result = Result()
    payload = json.dumps(body).encode()
    head = (
        f"POST {PATH} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    ).encode()
    writer = None
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            reader, writer = await asyncio.open_connection(host, port, limit=1 << 22)
            writer.write(head + payload)
            await writer.drain()
            await _consume(reader, start, result)
        wanted = (len(body["prompt"]), body["max_tokens"])
        if (result.prompt_tokens, result.output_tokens) != wanted:
            raise StreamError(
                f"wrong length: prompt {result.prompt_tokens} and output {result.output_tokens} tokens, "
                f"expected {wanted[0]} and {wanted[1]}"
            )
        result.ok = True
    except StreamError as exc:
        result.error = str(exc)
    except TimeoutError:
        result.error = f"timed out after {timeout} s"
    except asyncio.IncompleteReadError:
        result.error = "disconnected mid-stream"
    except (OSError, ValueError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        result.latency_s = time.perf_counter() - start
        if writer is not None:
            writer.close()
    return result


async def closed_loop(
    host: str, port: int, bodies: Sequence[Mapping[str, Any]], concurrency: int, *, timeout: float = 600
) -> tuple[float, list[Result]]:
    """Keep `concurrency` requests in flight until all are sent. Returns the wall time and results in body order."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    results: list[Result] = [Result() for _ in bodies]
    queue = iter(enumerate(bodies))

    async def worker() -> None:
        for i, body in queue:
            results[i] = await request(host, port, body, timeout=timeout)

    start = time.perf_counter()
    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, len(bodies))):
            group.create_task(worker())
    return time.perf_counter() - start, results


def run_round(
    host: str, port: int, bodies: Sequence[Mapping[str, Any]], concurrency: int, *, timeout: float = 600
) -> dict[str, Any]:
    wall, results = asyncio.run(closed_loop(host, port, bodies, concurrency, timeout=timeout))
    return {"wall_s": wall, "requests": [asdict(r) for r in results]}
