"""Focus belongs to the reviewed spec, check and failing node on this revision."""

import hashlib
from dataclasses import asdict
from types import SimpleNamespace

import kernel_check_validator as validator
import kernel_focused_red as focus
import kernel_witness_execution as execution
import pytest
from test_focused_red_delivery import _consistent, _request

SPEC = "Each input maps to one."
CHECK = "def test_value():\n    assert value() == 1\n"


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def runtime(monkeypatch):
    for switch in ("SPEC_WITNESSES", "WITNESS_DECOUPLED", "CHECK_VALIDATOR", "FOCUSED_RED"):
        monkeypatch.setenv("STATEFRAME_" + switch, "on")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "off")
    monkeypatch.setenv("STATEFRAME_DECOMP_ATOMS", "off")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "low")
    monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_MAX_CALLS", "2")
    monkeypatch.delenv("STATEFRAME_REASONING_PROFILE", raising=False)
    monkeypatch.delenv("STATEFRAME_REASONING_MODE", raising=False)
    state = {"sources": {}, "delivered": {}, "decomp_atoms": False}
    rail = {"witness_execution": state, "witness_frozen": {}}
    return SimpleNamespace(_blind_witness_state=rail, journal=SimpleNamespace(emit=lambda *args, **kwargs: None))


def _review(runtime, spec=SPEC, check=CHECK):
    reviewer = validator.build(spec, send=_consistent, emit=runtime.journal.emit,
                               state=runtime._blind_witness_state, model="scripted")
    return reviewer.review("O1", check).outcome


def _failure(runtime, tmp_path, revision, observed, *, case="one", check=CHECK):
    frozen = tmp_path / f"{revision}.py"
    frozen.write_bytes(check.encode())
    digest = _digest(check)
    path = "tests/_witness/test_W_O1.py"
    row = execution.WitnessVerdict("O1", f"{path}::test_value[{case}]", revision, "product_red",
                                   f"AssertionError: assert {observed} == 1", "receipt-" + revision)
    rail = runtime._blind_witness_state
    rail["witness_frozen"]["O1"] = {"frozen": str(frozen), "sha256": digest}
    rail["witness_execution"].update(revision=revision, receipts=[asdict(row)],
                                     sources={"O1": {"path": path, "sha256": digest}},
                                     witness_lines={row.receipt_id: 2})


@pytest.mark.parametrize("reason", ["disabled", "reasoning_off", "other_spec"])
def test_cached_verdict_requires_active_review_for_this_spec(runtime, tmp_path, monkeypatch, reason):
    assert _review(runtime) == "consistent"
    _failure(runtime, tmp_path, "first", 2)
    assert focus.SOURCE_HEADER in _request(runtime, "initial")
    rail = runtime._blind_witness_state
    if reason == "disabled":
        monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR", "off")
    elif reason == "reasoning_off":
        monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_REASONING_EFFORT", "none")
        assert _review(runtime) == "skipped_reasoning_off"
    else:
        monkeypatch.setenv("STATEFRAME_CHECK_VALIDATOR_MAX_CALLS", "1")
        assert _review(runtime, spec="Each input maps to zero.") == "skipped_budget"

    _failure(runtime, tmp_path, "second", 3)
    text = _request(runtime, "followup")
    assert focus.SOURCE_HEADER not in text
    assert "assert 3 == 1" in text  # still a live ordinary failure
    assert not focus.focused_id(rail)


@pytest.mark.parametrize("change", ["instance", "source", "same"])
def test_before_line_belongs_to_this_check_and_instance(runtime, tmp_path, change):
    assert _review(runtime) == "consistent"
    _failure(runtime, tmp_path, "first", 2)
    assert focus.SOURCE_HEADER in _request(runtime, "initial")
    check = CHECK.replace("assert value()", "assert other()") if change == "source" else CHECK
    if change == "source":
        assert _review(runtime, check=check) == "consistent"
    case = "two" if change == "instance" else "one"
    _failure(runtime, tmp_path, "second", 3, case=case, check=check)
    text = _request(runtime, "followup")
    assert focus.SOURCE_HEADER in text and f"failing instance: {case}" in text and "assert 3 == 1" in text
    assert ("observed before your edit" in text) == (change == "same")
    assert ("assert 2 == 1" in text) == (change == "same")
