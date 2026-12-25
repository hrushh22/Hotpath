import json
import os
import sys
import time
from pathlib import Path

import pytest

from hotpath.serving import bench, cli, report, servers
from hotpath.serving.workload import Workload

FAKE = Path(__file__).parent / "fixtures/serving/fake_server.py"


def fake_spec(*extra: str) -> servers.Spec:
    port = servers.free_port()
    return servers.Spec("vllm", [sys.executable, str(FAKE), "--port", str(port), *extra], port)


def gone(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_run_writes_every_round_and_stops_the_whole_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "child"
    workload = Workload(prompt_tokens=8, output_tokens=4, rounds=10, levels=(1, 4), requests=(2, 4))
    spec = fake_spec("--child-pid-file", str(pid_file))
    with servers.Server(spec, tmp_path / "log", start_timeout=30) as server:
        assert server.version is not None and "fake" in server.version
        parent = server.pid
        result = bench.run(server, workload, tmp_path / "out.json", weight_format="fp16")
    assert parent is not None and gone(parent) and gone(int(pid_file.read_text()))
    assert json.loads((tmp_path / "out.json").read_text())["complete"]
    assert {k: len(v) for k, v in result["levels"].items()} == {"1": 10, "4": 10}
    table = report.summary([result])
    assert "0/20" in table and "0/40" in table and "[" in table


def test_group_is_stopped_when_the_caller_fails(tmp_path: Path) -> None:
    pid_file = tmp_path / "child"
    with (
        pytest.raises(KeyboardInterrupt),
        servers.Server(fake_spec("--child-pid-file", str(pid_file)), tmp_path / "log", start_timeout=30),
    ):
        raise KeyboardInterrupt
    assert gone(int(pid_file.read_text()))


def test_crash_at_startup_reports_the_log(tmp_path: Path) -> None:
    with (
        pytest.raises(servers.ServerError, match="(?s)code 3 during startup.*CUDA error: fake failure"),
        servers.Server(fake_spec("--startup", "crash"), tmp_path / "log", start_timeout=30),
    ):
        pass


def test_startup_deadline_stops_the_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "child"
    spec = fake_spec("--startup", "silent", "--child-pid-file", str(pid_file))
    # long enough for the fake to start its child even on a busy machine
    with (
        pytest.raises(servers.ServerError, match="(?s)not healthy after.*loading forever"),
        servers.Server(spec, tmp_path / "log", start_timeout=5),
    ):
        pass
    assert gone(int(pid_file.read_text()))


def test_a_port_in_use_is_refused(tmp_path: Path) -> None:
    spec = fake_spec()
    second = servers.Server(spec, tmp_path / "log2")
    with servers.Server(spec, tmp_path / "log", start_timeout=30) as first:
        assert first.alive()
        with pytest.raises(servers.ServerError, match="already in use"):
            second.__enter__()


def test_missing_binary(tmp_path: Path) -> None:
    spec = servers.Spec("llama.cpp", ["hotpath-no-such-server"], servers.free_port())
    with pytest.raises(servers.ServerError, match="could not start"), servers.Server(spec, tmp_path / "log"):
        pass


def test_a_server_that_fails_every_request_ends_the_run(tmp_path: Path) -> None:
    workload = Workload(prompt_tokens=8, output_tokens=4, rounds=1, levels=(1,), requests=(2,))
    with (
        servers.Server(fake_spec("--mode", "http_error"), tmp_path / "log", start_timeout=30) as server,
        pytest.raises(servers.ServerError, match="failed every warm-up request.*HTTP 500"),
    ):
        bench.run(server, workload, tmp_path / "out.json", weight_format="fp16")
    assert not json.loads((tmp_path / "out.json").read_text())["complete"]


def test_launchers_listen_on_localhost_only_and_turn_caching_off(tmp_path: Path) -> None:
    llama = servers.llamacpp("llama-server", tmp_path / "m.gguf", port=1, slots=16, context=648)
    vllm = servers.vllm("vllm", tmp_path, port=2, context=648, quantization="bitsandbytes")
    for spec in (llama, vllm):
        assert spec.command[spec.command.index("--host") + 1] == "127.0.0.1"
    assert "--no-cache-prompt" in llama.command and llama.extra_body == {"cache_prompt": False}
    assert llama.command[llama.command.index("--ctx-size") + 1] == str(16 * 648)
    assert "--no-enable-prefix-caching" in vllm.command
    assert vllm.command[-2:] == ["--quantization", "bitsandbytes"]
    assert vllm.command[vllm.command.index("--dtype") + 1] == "float16"
    tuned = servers.llamacpp("s", tmp_path / "m", port=1, slots=1, context=8, tuned=["--threads", "16"])
    assert tuned.command[-2:] == ["--threads", "16"] and "--threads" not in llama.command


def test_command_line_run_and_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    binary = tmp_path / "llama-server"  # stands in for the real one and ignores the flags it does not know
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    binary.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"not a real model")
    out = tmp_path / "result.json"
    cli.main(
        ["run", "llamacpp", "--binary", str(binary), "--model", str(model), "--format", "q4", "--out", str(out),
         "--log", str(tmp_path / "log"), "--prompt-tokens", "8", "--output-tokens", "4", "--rounds", "2",
         "--levels", "1,2", "--requests", "2,2", "--start-timeout", "30", "--threads", "3",
         "--ubatch", "128", "--flash-attn", "on"]
    )  # fmt: skip
    saved = json.loads(out.read_text())
    assert saved["server"]["command"][-6:] == ["--threads", "3", "--ubatch-size", "128", "--flash-attn", "on"]
    assert saved["complete"] and saved["server"]["model"]["files"][0]["name"] == "model.gguf"
    capsys.readouterr()
    cli.main(["summary", str(out)])
    assert "4-bit (GGUF Q4_K_M)" in capsys.readouterr().out
