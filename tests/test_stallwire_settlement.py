"""Native feedback can precede the authoritative closure for the very same step."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import kernel_tokenlab_stall_breaker as stall
import pytest
from kernel_pilot import ActionJournal
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_step_ledger import StepLedger
from kernel_timeline import TimelineIndex
from kernel_tokens_row6_state import RepeatState


class Journal:
    def __init__(self):
        self.rows = []

    def emit(self, kind, **payload):
        row = {"kind": kind, **payload}
        self.rows.append(row)
        return row

    def events(self, kind):
        return [r for r in self.rows if r["kind"] == kind]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    # Only the signed callback boundaries and their real ledger, no solver.
    monkeypatch.setenv("STATEFRAME_CLOSE_STEP_HOIST", "on")
    rt = StateFrameRuntime.__new__(StateFrameRuntime)
    rt.owner = SimpleNamespace(current_step=0, _receipts=[], f2p_ids=("tests/",))
    rt.journal = Journal()
    rt.observations = []
    rt.step_ledger = StepLedger(directory=tmp_path)
    rt.stateframe_tokenlab_stallwire_mode = "on"
    rt.stateframe_tokenlab_stallwire_k = "5"
    rt.stateframe_capability_floor_mode = "on"
    rt.stateframe_fl_stall_rule_mode = "on"
    rt.tokens_row6_state = RepeatState("run", "request")
    rt.required_public_selectors = lambda: ("tests/",)
    rt._pending_working_note = rt.decision_state = rt.decision_continuity = None
    rt.retained = rt.frame_series = rt.continuation = None
    rt.revision = "sha256:" + hashlib.sha256(b"before").hexdigest()
    rt.binding = lambda: {
        "product_files": {"widget.py": rt.revision},
        "artifact": rt.revision,
        "environment": "fixture",
    }
    return rt


def start(rt, tool, result, *, auto=None, source="x = 1\n", line=1):
    step = len(rt.step_ledger.records)
    rt.owner.current_step = step
    rt.current_tool_call_id = call = f"call-{step}"
    kind = {
        "str_replace": "edit",
        "run_tests": "test",
        "read_check_receipt": "read",
    }.get(tool, tool)
    args = {"target": "tests/"} if kind == "test" else {"path": "widget.py"}
    if tool == "read":
        args.update(line=line)
    rt.step_ledger.start(tool, args, step, rt.binding(), tool_call_id=call)
    primary = {
        "kind": kind,
        "turn": step,
        "result_class": result,
        "receipt_id": f"r-{step}",
    }
    if tool == "read":
        primary["target_path"] = "widget.py"
        primary["delivery"] = {
            "path": "widget.py",
            "revision": rt.revision,
            "delivery_status": "DELIVERED",
            "host_outcome": "OBSERVED",
            "start_line": line,
            "selected_end_line": line,
            "page_bytes_sha256": "sha256:"
            + hashlib.sha256(source.encode()).hexdigest(),
            "requested_bytes_delivered": len(source.encode()),
        }
        rt.step_ledger.read_evidence(
            path="widget.py",
            revision=rt.revision,
            content=source,
            start_line=line,
            returned_lines=1,
            total_lines=10,
            delivery_status="DELIVERED",
            delivered_bytes=len(source.encode()),
        )
    rt.step_ledger.receipt(primary)
    rt.last_completed_receipt = primary
    if result == "APPLIED":
        rt.revision = "sha256:" + hashlib.sha256(b"after").hexdigest()
    if auto:
        # completed_receipt keeps the automatic test out of the step ledger.
        rt.last_completed_receipt = {
            "kind": "test",
            "turn": step,
            "result_class": auto,
            "receipt_id": f"auto-{step}",
        }
        rt._auto_verify_delivery = {
            "tool_call_id": call,
            "edit_receipt_id": primary["receipt_id"],
            "receipt_id": rt.last_completed_receipt["receipt_id"],
        }
    return (
        tool if tool == "read_check_receipt" else kind,
        source if tool == "read" else result,
    )


def settle(rt, tool, result, **kwargs):
    rt.observe(*start(rt, tool, result, **kwargs))
    rt.close_step([])
    records = [row["record"] for row in rt.journal.events("action_outcome_closed")]
    assert rt._stallwire_owner.seen_receipts == {r["step_record_id"] for r in records}
    assert len(records) == len(rt.step_ledger.records)
    assert not [e for e in rt.journal.rows if e["kind"].endswith("_error")]


@pytest.mark.parametrize("auto", ["GREEN", "RED"])
def test_auto_check_is_not_an_edit_result(runtime, auto):
    settle(runtime, "run_tests", "RED")
    settle(runtime, "shell", "NO_OP")
    settle(runtime, "shell", "NO_OP")
    settle(runtime, "str_replace", "APPLIED", auto=auto)
    assert not runtime.journal.events(stall.STALLWIRE_EVENT)
    assert not getattr(runtime, "_v46_mechanism_notice", "")
    assert not runtime._stallwire_owner.red_active
    assert runtime.last_completed_receipt["result_class"] == auto
    assert runtime._auto_verify_delivery["receipt_id"] == "auto-3"
    assert runtime.step_ledger.full_record(3)["result"] == "APPLIED"
    assert (
        runtime.journal.events("completion_owner_stall_rule_attempted")[-1]["result"]
        == "APPLIED"
    )


@pytest.mark.parametrize(
    "tool,result", [("shell", "NO_OP"), ("read", "OK"), ("run_tests", "RED")]
)
def test_five_repeats_after_no_op_are_five_decisions(runtime, tool, result):
    settle(runtime, "run_tests", "RED")
    settle(runtime, "edit", "NO_OP")
    assert runtime._stallwire_owner.no_progress_decisions == 1
    settle(runtime, "read", "OK")
    assert runtime._stallwire_owner.no_progress_decisions == 0
    for tick in range(1, 6):
        settle(runtime, tool, result)
        assert runtime._stallwire_owner.no_progress_decisions == tick
        assert bool(runtime.journal.events(stall.STALLWIRE_EVENT)) == (tick == 5)
    [signal] = runtime.journal.events(stall.STALLWIRE_EVENT)
    assert signal["step"] == 7
    assert len(runtime.journal.events("tokens_row6_observed")) == 8
    assert len(runtime.journal.events("observation_committed")) == 8


def test_changed_source_and_new_page_clear_stale_progress(runtime):
    settle(runtime, "run_tests", "RED")
    settle(runtime, "read", "OK")
    settle(runtime, "read", "OK")
    assert runtime._stallwire_owner.no_progress_decisions == 1
    settle(runtime, "read", "OK", source="y = 5\n", line=2)
    assert runtime._stallwire_owner.no_progress_decisions == 0
    settle(runtime, "edit", "APPLIED")
    settle(runtime, "run_tests", "RED")
    settle(runtime, "read", "OK")
    assert runtime._stallwire_owner.no_progress_decisions == 0
    assert len(runtime._stallwire_owner.seen_information) == 3


def test_interrupted_before_binding_then_recovered(runtime):
    runtime.observe(*start(runtime, "run_tests", "RED"))
    original = runtime.binding

    def interrupted():
        raise RuntimeError("no binding")

    runtime.binding = interrupted
    with pytest.raises(RuntimeError, match="no binding"):
        runtime.close_step([])
    assert runtime.step_ledger.pending and not hasattr(runtime, "_stallwire_owner")
    runtime.binding = original
    runtime.close_step([])
    runtime.close_step([])
    assert len(runtime._stallwire_owner.seen_receipts) == 1
    assert runtime._stallwire_owner.red_active


def test_closure_only_and_standalone_observation_still_work(runtime):
    start(runtime, "run_tests", "RED")
    runtime.close_step([])
    assert runtime._stallwire_owner.red_active
    runtime.step_ledger = None
    runtime.owner.current_step = 1
    runtime.last_completed_receipt = {
        "kind": "shell",
        "result_class": "NO_OP",
        "turn": 1,
        "receipt_id": "alone",
    }
    runtime.observe("shell", "no effect")
    assert runtime._stallwire_owner.no_progress_decisions == 1
    assert "alone" in runtime._stallwire_owner.seen_receipts


@pytest.mark.parametrize(
    "condition",
    ["stale", "turn", "mismatch", "ambiguous", "no-call", "host", "restored", "legacy"],
)
def test_uncertain_or_special_observation_keeps_existing_route(runtime, condition):
    observation = start(runtime, "read", "OK")
    r = runtime.last_completed_receipt
    if condition == "stale":
        r["receipt_id"] = "previous-id"
    elif condition == "turn":
        runtime.owner.current_step += 1
    elif condition == "mismatch":
        runtime.current_tool_call_id = "unrelated"
    elif condition == "ambiguous":
        runtime.step_ledger.receipt(dict(r))
    elif condition == "no-call":
        runtime.step_ledger.pending.pop("tool_call_id")
    elif condition == "host":
        r["model_opportunity"] = False
    elif condition == "restored":
        r["delivery"]["restored_after_eviction"] = True
    elif condition == "legacy":
        runtime.stateframe_capability_floor_mode = "off"
    runtime.observe(*observation)
    assert r["receipt_id"] in runtime._stallwire_owner.seen_receipts
    if condition == "host":
        assert runtime._stallwire_owner.host_failure_count == 1


@pytest.mark.parametrize("key", ["receipt_id", "edit_receipt_id", "tool_call_id"])
def test_unrelated_verification_cannot_mask_observation(runtime, key):
    action, result = start(runtime, "edit", "APPLIED", auto="RED")
    runtime._auto_verify_delivery[key] = "other"
    runtime.observe(action, result)
    assert runtime._stallwire_owner.seen_receipts == {"auto-0"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("delivery_status", "WITHHELD"),
        ("host_outcome", "STALE"),
        ("start_line", 2),
        ("page_bytes_sha256", "sha256:" + "0" * 64),
        ("revision", "stale"),
        ("requested_bytes_delivered", 0),
    ],
)
def test_no_delivery_or_stale_page_keeps_observation(runtime, field, value):
    settle(runtime, "run_tests", "RED")
    settle(runtime, "read_check_receipt", "HOST_OBSERVED")
    action, result = start(runtime, "read", "OK")
    runtime.last_completed_receipt["delivery"][field] = value
    runtime.observe(action, result)
    assert "r-2" in runtime._stallwire_owner.seen_receipts


def test_skipped_then_recovered_without_repeating_the_closed_action(runtime):
    settle(runtime, "run_tests", "RED")
    runtime.close_step([])
    assert len(runtime._stallwire_owner.seen_receipts) == 1
    action, result = start(runtime, "shell", "NO_OP")
    runtime.observe(action, result)
    runtime.observe(action, result)
    assert runtime._stallwire_owner.no_progress_decisions == 0
    runtime.close_step([])
    runtime.close_step([])
    assert runtime._stallwire_owner.no_progress_decisions == 1


def test_feedback_alone_never_changes_a_disabled_owner(runtime):
    runtime.stateframe_tokenlab_stallwire_mode = "off"
    runtime.observe(*start(runtime, "shell", "NO_OP"))
    runtime.close_step([])
    assert len(runtime.step_ledger.records) == 1
    assert not hasattr(runtime, "_stallwire_owner")


def empty_turn(rt, tool):
    """Exercise the same no-receipt feedback and bookkeeping as a truncated reply."""
    rt.journal.run_id = "synthetic"
    if not hasattr(rt, "actions"):
        rt.actions = ActionJournal()
        rt.timeline_index = TimelineIndex("synthetic")
    rt.artifact_hashes = rt.binding()["product_files"]
    rt.owner.current_step = len(rt.step_ledger.records)
    rt.start_action(tool, {}, charge_dispatch=False)
    assert not rt.step_ledger.pending["receipts"]
    rt.observe(tool, "No action executed")
    rt.close_step([])
    assert rt.step_ledger.records[-1]["result"] == "NO_EXECUTION_RECEIPT"
    assert not rt.journal.events("tokenlab_stallwire_error")


@pytest.mark.parametrize("tool", ["response_truncated", "length_cut_tool_refused"])
def test_previous_receipt_cannot_count_as_another_result_on_an_empty_turn(
    runtime, tool
):
    settle(runtime, "run_tests", "RED")
    for _ in range(3):
        settle(runtime, "shell", "NO_OP")
    empty_turn(runtime, tool)
    assert runtime._stallwire_owner.no_progress_decisions == 4
    assert not runtime.journal.events(stall.STALLWIRE_EVENT)
    empty_turn(runtime, tool)
    [signal] = runtime.journal.events(stall.STALLWIRE_EVENT)
    assert signal["step"] == 5
    assert runtime._stallwire_owner.no_progress_decisions == 5


def test_previous_automatic_failure_does_not_become_a_new_tool_result(runtime):
    settle(runtime, "edit", "APPLIED", auto="RED")
    runtime._deliver_auto_verify([])
    assert runtime._auto_verify_delivery is None
    empty_turn(runtime, "response_truncated")
    assert not runtime._stallwire_owner.red_active
    assert runtime._stallwire_owner.no_progress_decisions == 0


@pytest.mark.parametrize("unproven", ["other-id", "current", "unsettled", "host"])
def test_empty_turn_only_ignores_proven_settled_feedback(runtime, unproven):
    settle(runtime, "run_tests", "RED")
    runtime.owner.current_step = 1
    runtime.step_ledger.start("response_truncated", {}, 1, runtime.binding())
    receipt = runtime.last_completed_receipt
    if unproven == "other-id":
        receipt["receipt_id"] = "other"
    elif unproven == "current":
        receipt["turn"] = 1
    elif unproven == "unsettled":
        runtime._stallwire_owner = stall.StallWireOwner()
    else:
        receipt["model_opportunity"] = False
    runtime.observe("response_truncated", "No action executed")
    assert receipt["receipt_id"] in runtime._stallwire_owner.seen_receipts
    if unproven == "host":
        assert runtime._stallwire_owner.host_failure_count == 1
