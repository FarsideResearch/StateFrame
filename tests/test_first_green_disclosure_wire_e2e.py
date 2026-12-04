"""Exercise first-green disclosure with real automatic verification and wire capture."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored
from test_first_green_disclosure_wire import SWITCH
from test_jit_wire_delivery_e2e import ROOT, TASK, _repo, _step

from stateframe.scripted_endpoint import Script, serve

MARKER = b"GREEN LOCK / open counterexamples disclosure:"
CHECK_ID = "negative-input-contract"
# Supply the host's current-revision receipt at the observation seam. The CLI still edits
# the workspace, executes the public test, collects the counterexample and builds the wire.
HOST_RECEIPT_FIXTURE = """
_record_native = record_native_observation


def record_native_observation(runtime, **observation):
    receipt = _record_native(runtime, **observation)
    if observation.get("exit_code") == 0:
        counterexample = {
            "check_id": "negative-input-contract",
            "status": "COUNTEREXAMPLE",
            "execution": "EXECUTED",
            "revision": runtime.binding()["product_revision"],
            "expected": -3,
            "observed": 0,
        }
        runtime.host_check_receipts.append(counterexample)
    return receipt
"""


@pytest.mark.host_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
def test_first_green_disclosure_reaches_next_solver_request(tmp_path: Path) -> None:
    package_root = tmp_path / "fixture-src"
    shutil.copytree(ROOT / "src" / "stateframe", package_root / "stateframe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    adapter = package_root / "stateframe" / "engine" / "kernel_check_truth_adapter.py"
    with adapter.open("a", encoding="utf-8") as source:
        source.write("\n\n" + HOST_RECEIPT_FIXTURE)

    repo = _repo(tmp_path)
    profile = tmp_path / "profile.json"
    document = json.loads((ROOT / "src/stateframe/profiles/r2hc3.json").read_text())
    document["switches"].update({
        "STATEFRAME_AUTO_VERIFY": "on",
        "STATEFRAME_FIRST_GREEN_DISCLOSURE": "on",
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_SPEC_OBLIGATIONS": "off",
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_AUTHORED_WITNESS": "off",
        "STATEFRAME_BEHAVIOR_WITNESS": "off",
        "STATEFRAME_GAPS_WITNESSES": "off",
        "STATEFRAME_WITNESS_GATE_ALL_DONE": "off",
        "STATEFRAME_REQUIREMENT_RECHECK": "off",
        "STATEFRAME_LIVE_CE_CHALLENGE": "off",
        "STATEFRAME_READINESS_AUTHORITY": "off",
        "STATEFRAME_REPAIR_BLOCKS_DONE": "off",
    })
    profile.write_text(json.dumps(document))
    run = tmp_path / "run"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    with pytest.MonkeyPatch.context() as env:
        env.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
        environment.update({
            "STATEFRAME_HOME": isolated_stateframe_home(),
            "PYTHONPATH": str(package_root),
            "PYTHONDONTWRITEBYTECODE": "1",
            SWITCH: "on",
        })
    script = Script({"steps": [
        _step("str_replace", path="pkg/core.py", old_str="return a - b", new_str="return a + b if a >= 0 else 0"),
        _step("done", summary="Public check passes."),
    ], "tokenize": {"mode": "ok"}})
    server = serve(script)
    try:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
             "--run-dir", str(run), "--test-python", sys.executable, "--max-turns", "6",
             "--profile", str(profile), "--quiet"],
            env=environment, expected_seconds=240, run_dir=run)
    finally:
        server.shutdown()
        server.server_close()

    detail = result.stdout + result.stderr
    assert result.returncode == 0, detail
    events = measurement_events(run)
    computed = [row for row in events if row.get("kind") == "first_green_disclosure"]
    assert computed and computed[0]["counterexample_ids"] == [CHECK_ID], detail
    solver = [raw for raw in script.request_bytes if json.loads(raw).get("tools")]
    assert [i for i, raw in enumerate(solver) if MARKER in raw] == [1], detail
    assert solver[1].count(MARKER) == 1
    disclosure, = [
        line
        for message in json.loads(solver[1])["messages"]
        for line in (message.get("content") or "").splitlines()
        if line.startswith(MARKER.decode())
    ]
    assert f'open counterexamples ["{CHECK_ID}"]' in disclosure
    delivered, = [row for row in events if row.get("kind") == "first_green_disclosure_delivered"]
    assert delivered["revision"] == computed[0]["revision"]
    assert delivered["content_bytes"] == len(disclosure.encode())
    submissions = [row for row in events if row.get("kind") == "request_submitted"]
    assert delivered["request_id"] == submissions[1]["request_id"]
    assert not [row for row in events if row.get("content") == "first_green_disclosure"
                and row.get("kind") in {"content_delivery_missed", "content_delivery_lost"}]
    script.assert_consumed()
