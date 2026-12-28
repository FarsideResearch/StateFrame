"""Keep advisory claim extraction from blocking the native exchange path."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from kernel_reasoning_ledger import (
    MAX_CLAIM_TEXT,
    Claim,
    ReasoningLedger,
    extract_claims,
    validate_block,
)
from kernel_stateframe_runtime import StateFrameRuntime

CLIPPED_WORD = "So " + "x" * (MAX_CLAIM_TEXT - len("So  done…")) + " donee follows."


@pytest.mark.parametrize("bad_sentence", [
    "So no  changes are needed.",
    "So nothing\tleft to fix.",
    CLIPPED_WORD,
])
def test_admission_rejects_done_like_stored_text_before_kind_limit(bad_sentence):
    reasoning = (
        "So inspect the inputs in `pkg/core.py`. "
        "So isolate the configuration value. "
        + bad_sentence
    )
    claims = extract_claims(reasoning, turn=1, revision="before")
    assert [(claim.kind, claim.text) for claim in claims] == [
        ("CONCLUSION", "So inspect the inputs in `pkg/core.py`."),
        ("CONCLUSION", "So isolate the configuration value."),
    ]
    assert claims[0].footprint == ("core.py", "pkg", "pkg/core.py")
    assert [claim.id for claim in claims] == ["t1.0", "t1.1"]


def test_original_completion_filter_and_noncompletion_clipping_remain():
    assert extract_claims("So " + "x" * MAX_CLAIM_TEXT + " the work is done.",
                          turn=1, revision="before") == []
    safe = ("So check  `pkg/core.py` with " + "x" * MAX_CLAIM_TEXT
            + " using `tests/test_core.py`.")
    claim, = extract_claims(safe, turn=1, revision="before")
    assert claim.text.startswith("So check `pkg/core.py` with ")
    assert len(claim.text) == MAX_CLAIM_TEXT
    assert claim.text.endswith("…")
    assert "tests/test_core.py" in claim.footprint


def test_invalid_checkpoint_and_unrelated_validation_error_remain_loud():
    claim = Claim("c1", "CONCLUSION", "So no changes are needed.", 1, "before", ())
    with pytest.raises(ValueError, match="claim.text must never carry a done-like sentence"):
        claim.validate()
    state = ReasoningLedger().snapshot()
    state["claims"] = [claim.as_dict()]
    with pytest.raises(ValueError, match="claim.text must never carry a done-like sentence"):
        ReasoningLedger.from_state(state)
    with pytest.raises(ValueError, match="claim.turn must be a non-negative int"):
        extract_claims("So inspect the inputs.", turn=-1, revision="before")


@pytest.mark.parametrize(("exit_code", "outcome"), [(0, "TESTS_GREEN"), (1, "TESTS_RED")])
def test_native_exchange_retains_edit_and_measured_check(monkeypatch, exit_code, outcome):
    monkeypatch.setenv("STATEFRAME_REASONING_LEDGER", "on")
    monkeypatch.setenv("STATEFRAME_REASONING_ANCHOR", "off")
    monkeypatch.delenv("STATEFRAME_REASONING_LEDGER_MAX_TOKENS", raising=False)
    runtime = object.__new__(StateFrameRuntime)
    runtime.stateframe_f4_mode = "on"
    runtime.owner = SimpleNamespace(current_step=1)
    events = []
    runtime.journal = SimpleNamespace(emit=lambda kind, **row: events.append((kind, row)))
    messages = []
    edit = {
        "id": "edit",
        "type": "function",
        "function": {"name": "str_replace", "arguments": json.dumps({"path": "pkg/core.py"})},
    }
    check = {
        "id": "check",
        "type": "function",
        "function": {"name": "run_tests", "arguments": "{}"},
    }

    for call, revision, reasoning, result in (
        (edit, "edited", "So no  changes are needed.", "edit applied."),
        (check, "edited", CLIPPED_WORD, f"pytest exit {exit_code}\n"
         + ("1 passed" if exit_code == 0 else "FAILED tests/test_core.py::test_total")),
    ):
        runtime._last_capture = SimpleNamespace(
            request_id=call["id"],
            provider_tool_calls=[call],
            response_reasoning_content=reasoning,
        )
        messages.extend([
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": result},
        ])
        runtime._f4_record_real_exchanges(messages)
        runtime._f4_record_real_exchanges(messages)
        block = runtime._f4_reasoning_ledger_sync({"revision": revision}, "pkg/core.py")
        assert validate_block(block)

    ledger = runtime._f4_reasoning_ledger
    assert ledger.claims() == ()
    assert [receipt.outcome for receipt in ledger.receipts()] == ["EDIT_APPLIED", outcome]
    assert [receipt.revision for receipt in ledger.receipts()] == ["edited", "edited"]
    assert [(row["request_id"], row["claims"]) for name, row in events
            if name == "reasoning_ledger_evaluated"] == [("edit", 0), ("check", 0)]
    assert ReasoningLedger.from_state(ledger.snapshot()).snapshot() == ledger.snapshot()
