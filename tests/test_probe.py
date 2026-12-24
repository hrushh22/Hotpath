import getpass
import json
import socket
import sys

from hotpath.measure import manifest
from hotpath.probe import MARK, isolated


def test_manifest_is_json_and_leaves_out_personal_details() -> None:
    text = json.dumps({k: v for k, v in manifest.collect(seed=3).items() if k != "arguments"})
    assert json.loads(text)["seed"] == 3
    assert socket.gethostname() not in text
    assert f"/{getpass.getuser()}/" not in text


def test_missing_command_gives_none() -> None:
    assert manifest.run("hotpath-no-such-command") is None


def test_isolated_returns_the_result_line() -> None:
    code = f"print('noise'); print({MARK!r} + '{{\"ok\": true}}')"
    assert isolated([sys.executable, "-c", code], 30) == {"ok": True}


def test_isolated_survives_a_crash_and_a_hang() -> None:
    crash = isolated([sys.executable, "-c", "import os; os.abort()"], 30)
    assert not crash["ok"] and "exit code" in crash["error"]
    hang = isolated([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)
    assert not hang["ok"] and "timed out" in hang["error"]
