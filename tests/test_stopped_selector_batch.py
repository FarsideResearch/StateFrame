"""Stopped siblings cannot borrow passing verdicts or strand an authenticated check."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from _journal_reason_log import fresh_reason_log  # noqa: F401
from kernel_bolt import KernelBolt
from kernel_check_receipts import _execution_receipt_id, canonical_execution_id
from kernel_check_watchdog import (
    CheckWatchdog,
    CheckWatchdogConfig,
    IncompleteCheck,
    execution_stop_outcome,
    incomplete_label,
)
from kernel_continuation_evidence import binding_versions, classify_run_test_exit
from kernel_continuation_executive import ContinuationExecutive
from kernel_continuation_journal import ContinuationJournal
from kernel_continuation_runtime import LiveContinuation
from kernel_first_green_disclosure import _is_green
from kernel_measurement import digest
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_step_ledger import StepLedger
from kernel_tool_call_loop_breaker import _test_is_green
from kernel_verdict import evaluate_required_tests
from probes import react_repair as rr

# The journals are resumed from the head read before they close, so closing must not add problems that an earlier test left behind.
pytestmark = pytest.mark.usefixtures("fresh_reason_log")


def _stop():
    return CheckWatchdog(CheckWatchdogConfig(60)).stop_payload(
        cleanup_ok=True, cause="no_progress"
    )


def _begin(journal, selectors, binding):
    engine = ContinuationExecutive(journal)
    dependencies = binding_versions(binding)
    engine.apply(
        "create", new_id="root", objective="check both modules",
        pending_decision="run checks", dependencies=dependencies, turns=4,
        acceptance={"kind": "public_checks", "selectors": list(selectors)},
    )
    assert engine.choose_next(binding) == "root"
    args = {"target": " ".join(selectors)}
    arguments_hash = digest(args)
    ledger = StepLedger()
    ledger.start("run_tests", args, 1, binding)
    dispatch = journal.emit(
        "step_dispatch_binding", producer="stateframe_runtime",
        snapshot_id="snapshot", accepted=True, expected=binding, current=binding,
        continuation_id="root", continuation_effect_id="effect",
        request_id="request", step=1, tool="run_tests", arguments_hash=arguments_hash,
    )
    engine.apply(
        "begin_effect", intention_id="root", effect_id="effect",
        action_hash=digest({"tool": "run_tests", "arguments_hash": arguments_hash}),
        arguments_hash=arguments_hash, tool="run_tests", read_only=False,
        step=1, request_id="request", snapshot_id="snapshot",
        dispatch_ref=dispatch["event_id"], current_binding=binding,
        current_dependencies=dependencies,
    )
    lineage = {"continuation_id": "root", "continuation_effect_id": "effect",
               "continuation_dispatch_ref": dispatch["event_id"]}
    ledger.pending.update(lineage)
    owner = KernelBolt.__new__(KernelBolt)
    owner.run_id = journal.run_id
    owner.current_step = 1
    owner.current_request_id = "request"
    owner.audit_journal = journal
    owner._receipts = []
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = owner
    runtime.journal = journal
    runtime._last_product_edit_request_id = "prior"
    runtime.test_receipts = []
    runtime.continuation = SimpleNamespace(dispatch=dispatch, lineage=lambda: lineage)
    runtime.completed_receipt = lambda receipt, _: ledger.receipt(receipt)
    owner.measurement = runtime
    return engine, ledger, runtime, lineage


def _next_menu(engine):
    """Exercise the real next-request gate with an open read and no external effects."""
    live = LiveContinuation.__new__(LiveContinuation)
    live.engine = engine
    live.journal = engine.journal
    live.guarded_effects = None
    live.completed = live.certified = live.terminal_blocked = False
    live._stranded_blocker = live._stranded_revision = None
    live.reconcile_external_effects = set
    live.completion_finding = lambda: {"code": "CONTINUATION_BLOCKED"}
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.continuation = live
    runtime.system_outcome = None
    live.runtime = runtime
    result = runtime._finalize_continuation_menu(
        SimpleNamespace(request_id="next-request"),
        ({"function": {"name": "read"}}, {"function": {"name": "done"}}),
    )
    return None if result is None else result.overflow["kind"]


def _trial(tmp_path, monkeypatch, outcomes, *, nested=False, changed=None, force=None, exit_on_stop=-9):
    """Replace the subprocess launch only. Exercise runtime, receipt, ledger and restart."""
    selectors = tuple(f"tests/test_parcel_{i}.py" for i in range(len(outcomes)))
    binding = {"product_files": {"parcel.py": "sha256:initial"}, "harness_files": {}}
    manifest = {"origin": "test"}
    journal = ContinuationJournal(tmp_path, "parcel", manifest)
    try:
        engine, ledger, runtime, lineage = _begin(journal, selectors, binding)
        calls = []
        projected = []
        events = []

        def child(root, fn, selector, rel_hint, row=None):
            i = len(calls)
            calls.append(selector)
            code = outcomes[i]
            raw = exit_on_stop if code < 0 else code
            execution = canonical_execution_id(runtime, selector=selector, fresh=True)
            receipt = _execution_receipt_id(execution)
            fields = dict(
                producer="test_subprocess", request_id="request", selectors=[selector],
                selector_scope=[selector], binding=binding, after_binding=binding,
                canonical_check_execution_ids=[execution], canonical_check_receipt_ids=[receipt],
                binding_stable=True, exit_code=raw, **lineage,
            )
            if code < 0:
                stop = _stop()
                fields.update(execution_stop=stop, execution_complete=False,
                              termination_reason=stop["cause"], outcome=execution_stop_outcome(stop))
            if changed and i == changed[0]:
                fields.update(changed[1])
            if not fields.pop("omit", False):
                event = journal.emit("test_subprocess_completed", **fields)
                events.append(event)
                runtime._record_test_completion_receipt(event, [{
                    "execution_id": execution, "receipt_id": receipt,
                    "outcome": "INCOMPLETE" if code < 0 else "PASS" if code == 0 else "FAIL",
                }])
                projected.append(runtime.test_receipts[-1]["result_class"])
            if code < 0:
                return IncompleteCheck(incomplete_label(stop), stop, exit_code=raw)
            return f"pytest exit {code}\n" + ("ALL TESTS PASSED." if code == 0 else "1 failed")

        monkeypatch.setattr(rr, "run_tests", child)
        monkeypatch.setattr(rr, "_loaded_unit_policy_module", lambda: None)
        observation, codes = rr.run_tests_for_selectors(tmp_path, "parcel", selectors)
        code, resolved, proof = rr._test_action_result(
            observation, runtime, 0, tmp_path, selectors, None if nested else codes,
            explicit=True, generic=False,
        )
        result = force or classify_run_test_exit(code)
        runtime.owner.receipt(
            "test", " ".join(selectors), " ".join(selectors), result,
            test_output=observation, test_batch_sha256=proof,
        )
        ledger.feedback(str(observation))
        closure = journal.emit("action_outcome_closed", record=ledger.close([], binding))
        engine.settle_host_effect(effect_id="effect", receipt_ref=closure["event_id"],
                                  current_binding=binding)
        status = engine.state.effects["effect"].status
        required = evaluate_required_tests(binding, selectors, events).state
        assert calls == list(selectors)
        assert closure["record"]["result"] == result
        path, head = journal.path, journal.head
    finally:
        journal.close()
    replay = ContinuationJournal.resume(
        path, task_id="parcel", manifest=manifest, expected_head=head)
    try:
        resumed = ContinuationExecutive(replay)
        assert resumed.state.effects["effect"].status == status
        assert _next_menu(resumed) == ("CONTINUATION_BLOCKED" if status == "unknown" else None)
        assert calls == list(selectors)
    finally:
        replay.close()
    return SimpleNamespace(
        result=result, status=status, required=required, projected=projected,
        observation=observation, codes=resolved, proof=proof,
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("outcomes", [(0, -1), (-1, 0), (-1, -1), (0, -1, 0)])
def test_authenticated_stop_settles_without_passing(tmp_path, monkeypatch, outcomes, nested):
    run = _trial(tmp_path, monkeypatch, outcomes, nested=nested)
    assert run.codes == outcomes
    assert run.proof
    assert (run.result, run.status, run.required) == ("NO_VERDICT", "not_applied", "UNRESOLVED")
    assert not _is_green(run.observation)
    assert not _test_is_green(run.observation)


@pytest.mark.parametrize("outcomes,result,required", [
    ((0, 0), "GREEN", "SATISFIED"),
    ((1, -1), "RED", "VIOLATED"),
    ((-1, 1), "RED", "VIOLATED"),
])
def test_complete_results_retain_their_authority(tmp_path, monkeypatch, outcomes, result, required):
    run = _trial(tmp_path, monkeypatch, outcomes)
    assert not run.proof
    assert (run.result, run.status, run.required) == (result, "applied", required)
    assert _is_green(run.observation) is (result == "GREEN")
    assert _test_is_green(run.observation) is (result == "GREEN")


@pytest.mark.parametrize("changed", [
    (0, {"omit": True}),
    (1, {"omit": True}),
    (0, {"continuation_id": "other"}),
    (0, {"continuation_dispatch_ref": "other"}),
    (0, {"continuation_effect_id": "other"}),
    (0, {"request_id": "other"}),
    (1, {"binding_stable": False}),
    (0, {"binding": {}}),
    (1, {"after_binding": {}}),
    (0, {"replay_green_injected": True}),
    (1, {"selector_scope": []}),
    (0, {"canonical_check_execution_ids": ["other"]}),
    (1, {"canonical_check_receipt_ids": ["other"]}),
    (1, {"selector_scope": ["tests/test_parcel_0.py"], "selectors": ["tests/test_parcel_0.py"]}),
    (1, {"selector_scope": ["tests/test_other.py"], "selectors": ["tests/test_other.py"]}),
    (1, {"execution_stop": dict(_stop(), cleanup_ok=False)}),
    (1, {"execution_stop": dict(_stop(), scope="shell")}),
    (1, {"execution_stop": {"schema": "invalid"}}),
    (0, {"test_integrity": {"status": "FAIL"}}),
    (1, {"execution_complete": True}),
    (1, {"termination_reason": "cancelled"}),
    (1, {"outcome": "PASS"}),
    (0, {"exit_code": 1}),
    (0, {"execution_complete": False}),
    (0, {"execution_complete": None}),
    (0, {"exit_code": None}),
    (0, {"exit_code": False}),
])
def test_unmatched_incomplete_and_unstable_must_block(tmp_path, monkeypatch, changed):
    run = _trial(tmp_path, monkeypatch, (0, -1), changed=changed)
    assert (run.result, run.status) == ("NO_VERDICT", "unknown")


@pytest.mark.parametrize("exit_on_stop", [-9, 0, None, False, "0"])
@pytest.mark.parametrize("force", ["GREEN", "PARTIAL_PASS"])
def test_old_green_cannot_override_a_stop(tmp_path, monkeypatch, exit_on_stop, force):
    run = _trial(tmp_path, monkeypatch, (0, -1), force=force, exit_on_stop=exit_on_stop)
    assert run.status == "unknown"
    assert run.projected == ["GREEN", "UNKNOWN"]
    assert run.required != "SATISFIED"


@pytest.mark.parametrize("text", [
    "pytest exit -1\npytest exit 0\nALL TESTS PASSED.",
    "check incomplete: no progress\npytest exit 0\nALL TESTS PASSED.",
    "did not complete: stopped\ncheck exit 0\nALL TESTS PASSED.",
])
def test_nested_pass_never_supplies_an_aggregate_verdict(text):
    assert rr._selector_exit_code(text) is None
    assert not _is_green(text)
    assert not _test_is_green(text)


def test_typed_stop_and_failed_unit_outrank_a_projected_pass():
    text = "pytest exit 0\nALL TESTS PASSED."
    interrupted = IncompleteCheck(text, _stop(), exit_code=0)
    unit_failure = rr._UnitCheckText(text)
    unit_failure.unit_exit = 1
    assert rr._selector_exit_code(interrupted) is None
    assert rr._selector_exit_code(unit_failure) == 1
    for observation in (interrupted, unit_failure):
        assert not _is_green(observation)
        assert not _test_is_green(observation)
    assert not _is_green({"exit_code": False})
    assert not _is_green({"execution_complete": False, "exit_code": 0})
