"""Check completion refusal explanations at the request serialization boundary."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_refusal_compact as compact
import kernel_wire_delivery as delivery
import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored, sandbox_test_python
from kernel_measurement import _serialize_final_request_body, _settle_wire_delivery
from test_jit_wire_delivery_e2e import (
    EDIT,
    FIX,
    ROOT,
    TASK,
    _kind,
    _profile,
    _repo,
    _step,
)

from stateframe.scripted_endpoint import Script, serve


def _json_bytes(text: str) -> bytes:
    return json.dumps(text)[1:-1].encode("ascii")


@pytest.fixture
def refusal_runtime(monkeypatch):
    monkeypatch.setenv(compact.MODE_ENV, "on")
    delivery.reset()
    delivery.reset_carry()
    runtime = SimpleNamespace(
        journal=Mock(),
        _last_completion_decision=SimpleNamespace(
            accepted=False, reason_codes=("CHECK_FAILED",), needs_work_ids=("tests/test_café.py",),
        ),
    )
    try:
        yield runtime
    finally:
        delivery.reset_carry()
        delivery.reset()


@pytest.mark.parametrize("keep_panel", [True, False], ids=["full-panel", "header-only"])
def test_refusal_receipt_uses_serialized_panel(refusal_runtime, keep_panel):
    runtime = refusal_runtime
    request_id = "solver-1"
    tools = [{"type": "function", "function": {"name": "read"}}]
    panel = compact.render(runtime, runtime._last_completion_decision, tools)
    compact.queue_on_wire(runtime, tools, request_id=request_id)

    assert "code=CHECK_FAILED" in panel
    [rendered] = runtime.journal.emit.call_args_list
    assert rendered.args == ("refusal_compact_rendered",)
    assert {"delivered", "marker_present"}.isdisjoint(rendered.kwargs)

    messages = [{"role": "user", "content": "Repair the failing check."}]
    assert delivery.append_carried(messages, request_id=request_id, call_purpose="ORDINARY")
    # Refit the same request from a rebuilt body, without queuing a duplicate receipt.
    compact.queue_on_wire(runtime, tools, request_id=request_id)
    messages = [{"role": "user", "content": "Repair the failing check."}]
    assert delivery.append_carried(messages, request_id=request_id, call_purpose="ORDINARY")
    if not keep_panel:
        # A projection can retain the header while dropping the actual explanation.
        messages[-1]["content"] = compact.START
    capture = SimpleNamespace(call_purpose="ORDINARY", journal=runtime.journal)
    before = list(runtime.journal.emit.call_args_list)
    wire = _serialize_final_request_body({"messages": messages}, runtime, request_id, capture)
    assert runtime.journal.emit.call_args_list == before
    _settle_wire_delivery(wire, capture, request_id, submitted=True)

    assert (_json_bytes(panel) in wire) is keep_panel
    expected = "refusal_compact_delivered" if keep_panel else "content_delivery_missed"
    [receipt] = [call for call in runtime.journal.emit.call_args_list
                 if call.args[0] in {"refusal_compact_delivered", "content_delivery_missed"}]
    assert receipt.args[0] == expected
    assert receipt.kwargs["request_id"] == request_id
    assert receipt.kwargs["content_bytes"] == len(panel.encode("utf-8"))
    if not keep_panel:
        assert receipt.kwargs["content"] == "refusal_compact"
        assert receipt.kwargs["misses"] == 1


@pytest.mark.host_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
def test_next_solver_request_contains_the_refusal_explanation(tmp_path: Path) -> None:
    repo, run = _repo(tmp_path), tmp_path / "run"
    profile = _profile(tmp_path)
    document = json.loads(profile.read_text())
    document["switches"].update({
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLEARING_LINES": "off",
    })
    profile.write_text(json.dumps(document))
    script = Script({"tokenize": {"mode": "ok"}, "steps": [
        _step("str_replace", **EDIT),
        _step("done", summary="The first edit fixes the check."),
        _step("done", summary="Request verification against the failing check."),
        _step("str_replace", **FIX),
        _step("done", summary="The check now passes."),
    ]})
    home = tmp_path / "home"
    home.mkdir()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    with pytest.MonkeyPatch.context() as env:
        env.setenv("STATEFRAME_HOME", str(home))
        environment.update(STATEFRAME_HOME=isolated_stateframe_home(), PYTHONPATH=str(ROOT / "src"),
                           PYTHONDONTWRITEBYTECODE="1")
    with sandbox_test_python(sys.executable) as test_python, serve(script) as server:
        try:
            result = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", script.model,
                 "--run-dir", str(run), "--test-python", test_python, "--check", "tests/test_core.py",
                 "--max-turns", "6", "--profile", str(profile), "--quiet"],
                env=environment, expected_seconds=240, run_dir=run,
            )
        finally:
            server.shutdown()

    events = measurement_events(run)
    solver = [raw for raw in script.request_bytes if json.loads(raw).get("tools")]
    assert len(solver) >= 4, result.stdout + result.stderr
    [refusal] = [event for event in events if _kind(event) == "observation_committed"
                 and event["observation"].get("action") == "done"
                 and "tests/test_core.py::test_add failed" in event["observation"]["observation"]]
    assert any(_kind(event) == "skeptic_fired" for event in events)
    wire = solver[3]
    # The catalog blocker is the renderer's highest-priority finding in this fixture.
    panel = (
        f"{compact.START}\ncode=CATALOG_UNKNOWN; stale item=continuation binding/dependencies; "
        f"available refresh action=read the current public check\n{compact.END}"
    )
    assert wire.count(_json_bytes(panel)) == 1, "refusal never reached the next solver request intact"
    digest = "sha256:" + hashlib.sha256(wire).hexdigest()
    [submission] = [event for event in events if _kind(event) == "request_submitted"
                    and event.get("request_body_digest") == digest]
    request_id = submission["request_id"]
    [receipt] = [event for event in events if _kind(event) == "refusal_compact_delivered"
                 and event.get("request_id") == request_id]
    [rendered] = [event for event in events if _kind(event) == "refusal_compact_rendered"
                  and event.get("request_id") == request_id]
    assert refusal["sequence"] < rendered["sequence"] < submission["sequence"] < receipt["sequence"]
    assert rendered["content_bytes"] == receipt["content_bytes"] == len(panel.encode("utf-8"))
