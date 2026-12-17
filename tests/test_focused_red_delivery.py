"""A held check must not hide a different failure that still blocks completion."""

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import kernel_check_validator as validator
import kernel_done_deferral as done
import kernel_focused_red as focus
import kernel_witness_execution as execution
import pytest
from kernel_first_green_disclosure import carry_witness_reds, settle_witness_reds


def _consistent(body, contract):
    arguments = {"verdict": "consistent", "reason": "Matches the request.",
                 "document_sentence": "", "check_line": ""}
    tool = {"name": validator.TOOL_NAME, "arguments": json.dumps(arguments)}
    return {"finish_reason": "tool_calls", "usage": {"completion_tokens": 100},
            "message": {"content": "", "tool_calls": [{"id": "one", "type": "function", "function": tool}]}}


def _request(runtime, request_id):
    messages = [{"role": "user", "content": "Check both functions."}]
    reds = carry_witness_reds(runtime, messages, call_purpose="ORDINARY")
    body = {"messages": messages}
    settle_witness_reds(runtime, runtime.journal, reds, json.dumps(body).encode(), body, request_id)
    return "\n".join(row["content"] for row in messages[1:])


@pytest.mark.parametrize("wait", ["setup_error", "not_executed"])
def test_held_focus_still_shows_the_current_blocker(tmp_path, monkeypatch, wait):
    for switch in ("SPEC_WITNESSES", "WITNESS_DECOUPLED", "TESTMAKER", "DECOMP_ATOMS", "DONE_DEFERRAL",
                   "CHECK_VALIDATOR", "FOCUSED_RED"):
        monkeypatch.setenv("STATEFRAME_" + switch, "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_MAX_CALLS", "2")
    monkeypatch.delenv("STATEFRAME_REASONING_MODE", raising=False)
    monkeypatch.delenv("STATEFRAME_REASONING_PROFILE", raising=False)
    state = {"revision": "first", "decomp_atoms": True, "sources": {}, "delivered": {}, "witness_lines": {}}
    rail = {"witness_execution": state, "witness_frozen": {}}
    journal = SimpleNamespace(emit=lambda *args, **kwargs: None)
    runtime = SimpleNamespace(_blind_witness_state=rail, journal=journal)
    reviewer = validator.build("Both functions return one.", send=_consistent, emit=journal.emit,
                               state=rail, model="scripted")
    for ident in ("O1", "O2"):
        code = f"def test_{ident}():\n    assert get_{ident}() == 1\n"
        path = tmp_path / f"test_W_{ident}.py"
        path.write_bytes(code.encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rail["witness_frozen"][ident] = {"frozen": str(path), "sha256": digest}
        state["sources"][ident] = {"path": f"tests/_witness/{path.name}", "sha256": digest}
        assert reviewer.review(ident, code).outcome == "consistent"

    def receipt(ident, revision, outcome="product_red"):
        node = state["sources"][ident]["path"] + "::test_" + ident
        output = "construction: import error" if outcome == "setup_error" else "AssertionError: assert 3 == 1"
        return asdict(execution.WitnessVerdict(ident, node, revision, outcome, output, ident + revision))

    state.update(receipts=[receipt("O1", "first")], witness_lines={"O1first": 2})
    assert focus.SOURCE_HEADER in _request(runtime, "initial")
    assert focus.focused_id(rail) == "O1"

    # One import broke, or this check has no fresh result. Only O2 can explain the refusal.
    old = receipt("O1", "second", "setup_error") if wait == "setup_error" else receipt("O1", "first")
    state.update(revision="second", receipts=[old, receipt("O2", "second")], witness_lines={"O2second": 2})
    assert done.decide(runtime, journal)["reds"] == ["O2second"]
    assert execution.red_reshow_pending(rail)
    text = _request(runtime, "retry")
    assert "O2" in text and "assert 3 == 1" in text and "O1" not in text
    assert focus.SOURCE_HEADER not in text
    assert focus.focused_id(rail) == "O1"
    assert state["delivered"]["O2second"] == "retry"
    assert not execution.red_reshow_pending(rail)
