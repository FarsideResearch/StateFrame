"""Verify the impacted-suite receipt in the actual solver request."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

import kernel_wire_delivery as wire_delivery
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from engine_run import run_monitored, sandbox_test_python
from stateframe.scripted_endpoint import Script, make_handler
from test_jit_wire_delivery_e2e import EDIT, FIX, ROOT, TASK, _kind, _profile, _repo, _step, scripted_http_server

HEADER = "Full original suite (1 files; harness witnesses set aside): 0 passed, 1 failed, 0 errors."
FAILURE = "FAILED tests/test_core.py::test_add"


@pytest.mark.parametrize("other_text", ["", "Additional host evidence"])
def test_carrier_deduplicates_a_receipt_already_in_the_request(other_text: str) -> None:
    receipt = f"{HEADER}\n{FAILURE}"
    wire_delivery.reset()
    wire_delivery.reset_carry()
    try:
        wire_delivery.carry("impacted_suite_receipt", receipt)
        if other_text:
            wire_delivery.carry("other", other_text)
        observation = {"role": "tool", "content": f"pytest exit 2\n{receipt}"}
        messages = [observation]
        wire_delivery.append_carried(messages, request_id="r1", call_purpose="ORDINARY")
        expected = [observation] + ([{"role": "user", "content": other_text}] if other_text else [])
        assert messages == expected

        rebuilt: list[dict[str, str]] = []
        wire_delivery.append_carried(rebuilt, request_id="r1", call_purpose="ORDINARY")
        assert rebuilt == expected[1:]
        assert wire_delivery.settle(json.dumps(rebuilt).encode(), request_id="r1",
                                    call_purpose="ORDINARY", journal=None) == bool(other_text)
        replacement: list[dict[str, str]] = []
        assert wire_delivery.append_carried(replacement, request_id="r2", call_purpose="ORDINARY")
        assert replacement == [{"role": "user", "content": receipt}]
    finally:
        wire_delivery.reset()
        wire_delivery.reset_carry()


def test_cached_retry_reuses_pending_impacted_suite_receipt() -> None:
    from kernel_impacted_suite import carry_receipt

    fresh = f"{HEADER}\n{FAILURE}"
    cached = f"{HEADER} (cached, same tree)\n{FAILURE}"
    unrelated = f"{HEADER}\nFAILED tests/test_core.py::test_other"
    wire_delivery.reset_carry()
    try:
        assert carry_receipt(fresh) == fresh
        assert carry_receipt(cached) == fresh
        assert carry_receipt(cached) == fresh
        assert carry_receipt(unrelated) == unrelated
        assert wire_delivery.carried_pending() == (
            ("impacted_suite_receipt", fresh), ("impacted_suite_receipt", unrelated),
        )
        messages: list[dict[str, str]] = []
        assert wire_delivery.append_carried(messages, request_id="r1", call_purpose="ORDINARY")
        assert wire_delivery.settle(json.dumps(messages).encode(), request_id="r1",
                                    call_purpose="ORDINARY", journal=None, submitted=True) == 2
        assert carry_receipt(cached) == cached
        assert wire_delivery.carried_pending() == (("impacted_suite_receipt", cached),)
    finally:
        wire_delivery.reset_carry()


@pytest.mark.host_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="engine sandboxing is exercised on Linux")
@pytest.mark.parametrize("with_authorship_manifest", [False, True], ids=["default", "authorship-manifest"])
def test_fresh_auto_verify_receipt_reaches_the_next_solver_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_authorship_manifest: bool,
) -> None:
    repo, run = _repo(tmp_path), tmp_path / "run"
    # This originally passing check detects the near-miss edit, even with witnesses set aside.
    (repo / "tests/test_core.py").write_text(
        "from pkg.core import add\n\ndef test_add():\n    assert add(2, 0) == 2\n"
    )
    witness = repo / "tests/_witness/test_host.py"
    witness.parent.mkdir()
    witness.write_text(
        "from pkg.core import add\n\nif add(2, 3) == 6:\n    import missing_host_witness_dependency\n"
    )
    # Auto-verify names the visible file. Include the witness in that check's collection.
    (repo / "pytest.ini").write_text("[pytest]\naddopts = tests\n")
    profile = _profile(tmp_path)
    document = json.loads(profile.read_text())
    document["switches"].update({
        "STATEFRAME_DESIGN_CALL": "off",
        "STATEFRAME_JIT_CLAUSES": "off",
        "STATEFRAME_JIT_CLEARING_LINES": "off",
        "STATEFRAME_GREEN_LOCK_REPAIR": "off",
        "STATEFRAME_IMPACTED_SUITE": "on",
    })
    if with_authorship_manifest:
        document["switches"]["STATEFRAME_HOST_ROW_IDENTITY"] = "on"
    profile.write_text(json.dumps(document))
    script = Script({"tokenize": {"mode": "ok"}, "steps": [
        # The queued read becomes the newest exchange before the next solver request.
        {**_step("str_replace", **EDIT),
         "also": [_step("read", path="pkg/core.py")]},
        _step("str_replace", **FIX),
        _step("done", summary="Done."),
    ]})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("STATEFRAME_HOME", str(home / ".stateframe"))
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(
        HOME=str(home),
        STATEFRAME_HOME=isolated_stateframe_home(),
        PYTHONPATH=os.pathsep.join(str(ROOT / path) for path in ("src", "src/stateframe/engine")),
        PYTHONDONTWRITEBYTECODE="1",
    )
    with sandbox_test_python(sys.executable) as test_python, scripted_http_server(make_handler(script)) as server:
        result = run_monitored(
            [sys.executable, "-m", "stateframe", "run", "--repo", str(repo), "--task", TASK,
             "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", script.model,
             "--run-dir", str(run), "--test-python", test_python, "--check", "tests/test_core.py",
             "--max-turns", "4", "--profile", str(profile), "--quiet"],
            env=environment, expected_seconds=240, run_dir=run, step="impacted receipt final-wire run",
        )

    events = measurement_events(run)
    solver = [raw for raw in script.request_bytes if json.loads(raw).get("tools")]
    assert len(solver) >= 2, result.stdout + result.stderr
    assert any(_kind(event) == "auto_verify_started" for event in events)
    receipt_events = [event for event in events if event.get("content") == "impacted_suite_receipt"
                      or _kind(event) == "impacted_suite_receipt_delivered"]
    assert HEADER.encode() not in solver[0]
    assert solver[1].count(HEADER.encode()) == 1, receipt_events
    assert HEADER.encode() + b" (cached, same tree)" not in solver[1]
    assert FAILURE.encode() in solver[1]
    assert [_kind(event) for event in receipt_events] == ["impacted_suite_receipt_delivered"], receipt_events

    if with_authorship_manifest:
        receipt = receipt_events[0]
        wire_hash = hashlib.sha256(solver[1]).hexdigest()
        preceding_events = events[:events.index(receipt)]
        assert any(
            _kind(event) == "host_authorship_manifest"
            and event.get("request_id") == receipt["request_id"]
            and event.get("body_sha256") == wire_hash
            for event in preceding_events
        ), "the sealed wire's authorship manifest must precede its delivery receipt"
