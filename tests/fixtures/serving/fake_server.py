"""A small OpenAI-style streaming server with controlled delays and faults, for tests."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from typing import Any


class FakeServer:
    """`mode` picks the behaviour. Delays are in seconds."""

    def __init__(
        self, mode: str = "ok", *, first_delay: float = 0.0, token_delay: float = 0.0, per_chunk: int = 1
    ) -> None:
        self.mode = mode
        self.first_delay = first_delay
        self.token_delay = token_delay
        self.per_chunk = per_chunk
        self.active = 0
        self.peak = 0
        self.bodies: list[dict[str, Any]] = []

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = (await reader.readline()).decode().split()
            length = 0
            while (line := await reader.readline()) not in (b"\r\n", b""):
                name, _, value = line.decode().partition(":")
                if name.lower() == "content-length":
                    length = int(value)
            body = await reader.readexactly(length)
            if not request:
                return
            if request[0] == "GET":
                await self._plain(writer, 200 if request[1] in ("/health", "/version") else 404, b'{"version": "fake"}')
                return
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                self.bodies.append(json.loads(body))
                await self._complete(writer, self.bodies[-1])
            finally:
                self.active -= 1
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def _plain(self, writer: asyncio.StreamWriter, status: int, body: bytes) -> None:
        head = f"HTTP/1.1 {status} X\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        writer.write(head.encode() + body)
        await writer.drain()

    async def _send(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        await writer.drain()

    async def _event(self, writer: asyncio.StreamWriter, payload: Any) -> None:
        await self._send(writer, b"data: " + json.dumps(payload).encode() + b"\n\n")

    async def _complete(self, writer: asyncio.StreamWriter, body: dict[str, Any]) -> None:
        if self.mode == "http_error":
            await self._plain(writer, 500, b"out of memory")
            return
        writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
        tokens = body["max_tokens"] - (1 if self.mode == "short" else 0)
        await asyncio.sleep(self.first_delay)
        sent = 0
        while sent < tokens:
            if sent:
                await asyncio.sleep(self.token_delay * self.per_chunk)
            sent += self.per_chunk
            await self._event(writer, {"choices": [{"text": "x" * self.per_chunk}]})
            if self.mode == "disconnect":
                return
            if self.mode == "malformed":
                await self._send(writer, b"data: {not json\n\n")
            if self.mode == "error_event":
                await self._event(writer, {"error": {"message": "slot failed"}})
            if self.mode == "hang":
                await asyncio.sleep(60)
        if self.mode != "no_usage":
            usage = {
                "prompt_tokens": len(body["prompt"]),
                "completion_tokens": tokens,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
            await self._event(writer, {"choices": [], "usage": usage})
        if self.mode != "no_done":
            # split across two writes: the client must join lines itself
            await self._send(writer, b"data: [DO")
            await self._send(writer, b"NE]\n\n")
        await self._send(writer, b"")


async def serve(args: argparse.Namespace) -> None:
    fake = FakeServer(args.mode)
    server = await asyncio.start_server(fake.handle, "127.0.0.1", args.port)
    async with server:
        await server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--mode", default="ok")
    ap.add_argument("--startup", choices=["serve", "crash", "silent"], default="serve")
    ap.add_argument("--child-pid-file")
    args, _ = ap.parse_known_args()
    if args.child_pid_file:  # a worker process, as real servers have, that only a group signal reaches
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        with open(args.child_pid_file, "w") as f:
            f.write(str(child.pid))
    if args.startup == "crash":
        print("CUDA error: fake failure", flush=True)
        sys.exit(3)
    if args.startup == "silent":
        print("loading forever", flush=True)
        import time

        time.sleep(60)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
