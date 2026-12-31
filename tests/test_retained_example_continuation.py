"""Verify retained-example state and accepted wire accounting at worker restart."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import kernel_continuation_restart as restart
import kernel_retained_example as example
import kernel_wire_delivery as carrier
import pytest
from _journal_reason_log import fresh_reason_log  # noqa: F401
from kernel_continuation_journal import ContinuationJournal
from kernel_measurement import digest
from kernel_pilot import ACTIVE_RUNTIME, ParentMeter
from kernel_read_fixes import ContinuationLimits
from test_resume_event_kind_classification import _checkpoint_worker
from test_retained_example import (
    FAIL,
    GREEN,
    NEW,
    NODE,
    PASS,
    PATH,
    RED,
    REVISION,
    completion,
)

# A refusal that an earlier test left in the process-wide problem list would be written into these journals when they close.
pytestmark = pytest.mark.usefixtures("fresh_reason_log")
_MESSAGES = [{"role": "user", "content": "Keep the formatting contract."}]


@pytest.fixture(autouse=True)
def restart_environment(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TRUE_RESUME", "on")
    monkeypatch.setenv("KERNEL_CONTINUATION_RESTART", "1")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "off")
    monkeypatch.setenv("STATEFRAME_STABLE_WIRE", "off")
    monkeypatch.setenv("STATEFRAME_CANDIDATE_RESTART_RECONCILE", "off")
    carrier.reset()
    yield
    carrier.reset()


@contextmanager
def _worker(path, *, parent=None, native=False):
    frame = {"step": 1}
    manifest = {"native_tool_batches": native}
    if parent is not None:
        manifest["parent_budget"] = {"limits": dict(parent.limits), "enforced": parent.enforce}
    with ContinuationJournal(path, "retained-example", manifest) as journal:
        journal.emit("snapshot_committed", snapshot_id=digest(frame), frame=frame)
        if parent is not None:
            parent.bind_journal(journal)
            journal.emit("parent_attached", budget=parent.snapshot())
        runtime = _checkpoint_worker(journal, path, digest(frame))
        if native:
            from kernel_native_restart import empty

            runtime.native_batch = SimpleNamespace(**empty())
        yield journal, runtime


def _arm(runtime):
    binding = runtime.binding()
    binding.update(product_revision=REVISION, authorization_scope="worktree", policy_identity="policy",
                   tenant_identity="local", harness_files={PATH: digest("original test")})
    runtime._row_role_parent_binding = {"product_files": {"app.py": digest("original product")}}
    runtime.test_receipts = [completion(binding)]
    example.observe(runtime, NODE, binding, RED, FAIL)
    assert runtime._retained_example is not None
    binding["harness_files"] = {PATH: NEW}
    binding["test_harness_revision"] = digest("revised harness")


def _checkpoint(runtime):
    restart.checkpoint(runtime, _MESSAGES, dict.fromkeys(restart.WORKER_FIELDS))


def _restoring(journal, runtime):
    restored = _checkpoint_worker(journal, runtime.owner.root, runtime.snapshot_id)
    restored.binding().update(deepcopy(runtime.binding()))
    return restored


def _send(runtime, request_id="request", *, shed=False, corrupt=False):
    example.queue(runtime, request_id)
    messages = deepcopy(_MESSAGES)
    carrier.append_carried(messages, request_id=request_id, call_purpose="ORDINARY", shed=int(shed))
    wire = json.dumps({"messages": messages}).encode()
    payload_hash = "sha256:" + hashlib.sha256(wire).hexdigest()
    marker = example.mark_submission(runtime, request_id, wire)
    assert (marker is None) is shed
    runtime.journal.emit("request_final_wire_prepared", request_id=request_id,
                         messages=messages, payload_sha256=payload_hash)
    sent = runtime.journal.emit("request_submitted", request_id=request_id, payload_hash=payload_hash,
                                payload_utf8=wire.decode(), payload=json.loads(wire), snapshot_id=runtime.snapshot_id,
                                **({example.SUBMISSION_KEY: {**marker, "payload_hash": digest("wrong bytes")}
                                    if corrupt else marker} if marker else {}))
    carrier.settle(wire, call_purpose="ORDINARY", journal=runtime.journal, request_id=request_id, submitted=True)
    return sent


def _answer(journal, submitted):
    return journal.emit("response_received", request_id=submitted["request_id"],
                        transport_attempt_id=submitted["event_id"], retained_example_accepted=True)


def test_clean_checkpoint_restores_exact_example_and_one_shot_latch(tmp_path):
    with _worker(tmp_path) as (journal, runtime):
        _arm(runtime)
        runtime._example_attempted = True
        runtime._example_recheck = (NODE, runtime.binding())
        runtime._example_result = ("unavailable", "no receipt")
        _checkpoint(runtime)
    with ContinuationJournal.resume(journal.path, task_id=journal.task_id,
                                    manifest=journal.manifest, expected_head=journal.head) as reopened:
        restored = _restoring(reopened, runtime)
        restart.restore_runtime(restored)
        assert restored._retained_example == runtime._retained_example
        assert restored._example_attempted is True
        assert getattr(restored, "_example_recheck", None) is None
        assert getattr(restored, "_example_result", None) is None
        assert restored._example_deliveries == ()
        assert example._offer(restored) is not None
        restored.binding()["authorization_scope"] = "changed scope"
        assert example._offer(restored) is None

        restored.binding()["authorization_scope"] = "worktree"
        restored.binding()["harness_files"] = {PATH: restored._retained_example.source}
        restored.test_receipts.append(completion(restored.binding(), PASS))
        example.observe(restored, NODE, restored.binding(), GREEN, PASS)
        assert restored._retained_example is None
        assert restored._example_attempted is True


@pytest.mark.parametrize("retry", ["clipped", "accepted", "compact_retry", "only_submitted", "wrong_payload"])
@pytest.mark.parametrize("historical", [False, True])
def test_actual_checkpoint_tail_counts_only_response_to_offered_wire(tmp_path, retry, historical):
    with _worker(tmp_path) as (journal, runtime):
        _arm(runtime)
        if historical:
            runtime.binding()["product_revision"] = digest("new product")
        _checkpoint(runtime)
        first = _send(runtime)
        assert runtime._example_deliveries == ()
        attempt = (_send(runtime, shed=True) if retry == "clipped" else
                   _send(runtime, corrupt=True) if retry == "wrong_payload" else first)
        if retry == "compact_retry":
            attempt = journal.emit(
                "request_submitted", request_id=first["request_id"], snapshot_id=first["snapshot_id"],
                payload_ref=first["event_id"], payload_hash=first["payload_hash"],
                **{example.SUBMISSION_KEY: first[example.SUBMISSION_KEY]})
        if retry != "only_submitted":
            response = _answer(journal, attempt)
            example.accept_response(runtime, attempt, response)
            example.accept_response(runtime, attempt, response)
        expected = ("request",) if retry in {"accepted", "compact_retry"} else ()
        assert runtime._example_deliveries == expected
        assert not any(row["kind"] in {"carried_content_on_wire", "content_delivery_missed",
                                       "retained_example_delivered"} for row in journal.records())
    with ContinuationJournal.resume(journal.path, task_id=journal.task_id,
                                    manifest=journal.manifest, expected_head=journal.head) as reopened:
        restored = _restoring(reopened, runtime)
        restart.restore_runtime(restored)
        assert restored._example_deliveries == expected
        # Keep the fixture at the lightweight checkpoint boundary it started with.
        restored.live_projection = None
        _checkpoint(restored)
        again = _restoring(reopened, restored)
        restart.restore_runtime(again)
        assert again._example_deliveries == expected


def test_observed_example_in_uncommitted_tail_still_refuses_restore(tmp_path):
    with _worker(tmp_path) as (journal, runtime):
        _arm(runtime)
        _checkpoint(runtime)
        stored = runtime._retained_example
        journal.emit("retained_example_rechecked", node=stored.node, source=stored.source,
                     receipt_id=stored.receipt_id, status="unavailable", dispatch=False)
        with pytest.raises(restart.WorkerResumeError, match="requires reconciliation: retained_example_rechecked"):
            restart.restore_runtime(_restoring(journal, runtime))


@pytest.mark.parametrize("received_batch", [True, False], ids=["accepted", "unconsumed"])
def test_native_interruption_also_requires_the_existing_batch_boundary(tmp_path, received_batch):
    with _worker(tmp_path, native=True) as (journal, runtime):
        _arm(runtime)
        _checkpoint(runtime)
        sent = _send(runtime)
        call = {"id": "read-app", "type": "function",
                "function": {"name": "read", "arguments": '{"path":"app.py"}'}}
        received = journal.emit(
            "response_received", request_id=sent["request_id"], transport_attempt_id=sent["event_id"],
            retained_example_accepted=True,
            response={"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]})
        restored = _restoring(journal, runtime)
        if not received_batch:
            with pytest.raises(restart.WorkerResumeError, match="unconsumed native response"):
                restart.restore_runtime(restored)
            return
        journal.emit("native_batch_received", request_id=sent["request_id"],
                     origin_response_event_id=received["event_id"], origin_snapshot_id=runtime.snapshot_id,
                     origin_binding=runtime.binding(), batch_size=1, calls=[call])
        restart.restore_runtime(restored)
        assert restored._example_deliveries == (sent["request_id"],)
        assert restored.resume_step == 1
        assert restored.resume_native_state["pending"][0]["provider_call_id"] == "read-app"


@pytest.mark.parametrize("budget_kind", ["automatic", "tool_work"])
def test_interrupted_check_debits_are_not_replayed(tmp_path, budget_kind):
    parent = ParentMeter(attempts=1, steps=20, enforce=True)
    with _worker(tmp_path, parent=parent) as (journal, runtime):
        _arm(runtime)
        _checkpoint(runtime)
        if budget_kind == "automatic":
            assert ContinuationLimits(20, automatic_check_limit=5, journal=journal).charge_automatic_check(selector=NODE)
            blocker = "continuation_unit_charged"
        else:
            parent.charge("tool_work", reason="test subprocess")
            blocker = "post-checkpoint dispatch cannot be retried"
        with pytest.raises(restart.WorkerResumeError, match=blocker):
            restart.restore_runtime(_restoring(journal, runtime))


def test_checkpoint_never_rebinds_an_example_to_another_receipt(tmp_path):
    with _worker(tmp_path) as (journal, runtime):
        _arm(runtime)
        runtime._example_attempted = True
        runtime.test_receipts[0]["canonical_check_receipt_ids"] = ["other execution"]
        _checkpoint(runtime)
        restored = _restoring(journal, runtime)
        restart.restore_runtime(restored)
        assert restored._retained_example is None
        assert restored._example_attempted is True


def test_checkpoint_cannot_claim_a_submitted_but_unanswered_offer(tmp_path):
    with _worker(tmp_path) as (journal, runtime):
        _arm(runtime)
        submit = _send(runtime)
        runtime._example_deliveries = (submit["request_id"],)
        _checkpoint(runtime)
        with pytest.raises(restart.WorkerResumeError, match="invalid retained example checkpoint"):
            restart.restore_runtime(_restoring(journal, runtime))


@pytest.mark.parametrize("tampered", [False, True])
def test_committed_recheck_restores_only_its_recorded_observation(tmp_path, monkeypatch, tampered):
    from probes import react_repair
    from test_retained_example_active import EXECUTION, child_report

    with _worker(tmp_path) as (journal, runtime):
        _arm(runtime)
        runtime.binding().update(product_revision=digest("next product"),
                                 harness_files={PATH: runtime._retained_example.source})
        runtime.owner.task_row = {"rel": "app.py"}
        path = runtime.owner.root / PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original test", encoding="utf-8")
        runtime.owner.f2p_ids = [NODE]
        runtime.required_public_selectors = lambda: [NODE]
        runtime._is_product_edit = lambda receipt: receipt["result_class"] == "APPLIED"
        runtime.decision_budget = ContinuationLimits(20, automatic_check_limit=4, journal=journal)
        monkeypatch.setattr(example.Recheck, "source_matches", lambda _check: True)

        def observed(root, _fn, _row, nodes, _deadline):
            assert nodes == [NODE]
            assert example.admit_recheck(runtime, root, nodes)
            example.capture(runtime, RED, runtime.binding(), code=1, child=child_report(),
                            execution_id=EXECUTION)

        monkeypatch.setattr(react_repair, "_run_visible_node_batches", observed)
        token = ACTIVE_RUNTIME.set(runtime)
        try:
            example.after_edit(runtime, {"result_class": "APPLIED"})
        finally:
            ACTIVE_RUNTIME.reset(token)
        assert runtime._retained_example.recheck_event_id
        assert runtime._retained_example.revision == runtime.binding()["product_revision"]
        if tampered:
            runtime._retained_example = replace(runtime._retained_example, observation="AssertionError: altered")
        _checkpoint(runtime)
        restored = _restoring(journal, runtime)
        if tampered:
            with pytest.raises(restart.WorkerResumeError, match="invalid retained example checkpoint"):
                restart.restore_runtime(restored)
        else:
            restart.restore_runtime(restored)
            assert restored._retained_example == runtime._retained_example
            assert restored._example_attempted


@pytest.mark.host_sandbox
@pytest.mark.parametrize("partial_product", [False, True], ids=["same_product", "partial_product"])
def test_retained_example_reaches_the_local_scripted_solver_wire(tmp_path, monkeypatch, partial_product):
    import enginecheck
    from test_jit_wire_delivery_e2e import _step
    from test_witness_decoupled_loop import _scenario

    # The fixture's HTTP adapter is a local scripted server. No inference runs.
    monkeypatch.delenv("KERNEL_CONTINUATION_RESTART", raising=False)
    monkeypatch.delenv("STATEFRAME_TRUE_RESUME", raising=False)
    path = "tests/test_negative.py"
    steps = [
        _step("file_create", path=path, content=(
            "from pkg.core import add\n\ndef test_negative():\n    assert add(-2, 3) == 1\n")),
        _step("run_tests", target=f"{path}::test_negative"),
        _step("str_replace", path=path, old_str="assert add(-2, 3) == 1", new_str="assert add(2, 3) == 5"),
        _step("read", path="pkg/core.py"),
        _step("str_replace", path="pkg/core.py", old_str="return abs(a) + b", new_str="return a + b"),
        _step("done", summary="Preserved arithmetic addition for negative inputs."),
    ]
    starter = "return abs(a) + b + 1" if partial_product else "return abs(a) + b"
    if partial_product:
        steps.insert(2, _step("str_replace", path="pkg/core.py", old_str=starter, new_str="return abs(a) + b"))
    scenario = _scenario(tmp_path, steps, starter=starter, profile_switches={
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_TESTMAKER": "off",
        "STATEFRAME_SITE_FACTS": "on",
        "STATEFRAME_ROW_ROLE": "on",
        "STATEFRAME_VISIBLE_NO_BREAK": "on",
        "STATEFRAME_VISIBLE_REFRESH": "on",
    })
    trace = enginecheck.run(scenario, tmp_path / "scripted")
    observed = [row for row in trace.events if row["kind"] == "retained_example_observed"]
    node = f"{path}::test_negative"
    check_rows = [row for row in trace.events if row.get("selector_scope") == [node]
                  and row["kind"] in {"test_subprocess_completed", "check_receipt"}]
    check_fields = ("kind", "exit_code", "outcome", "binding_stable", "execution_complete",
                    "reached_observation", "failure_phase", "canonical_check_execution_ids",
                    "canonical_check_receipt_ids", "execution_id", "receipt_id", "revision")
    actual_checks = [{key: row[key] for key in check_fields if key in row} for row in check_rows]
    assert any(row["kind"] == "test_subprocess_completed" and row.get("exit_code") == 1
               for row in check_rows), actual_checks
    assert len(observed) == 1, actual_checks
    assert observed[0]["node"] == node
    rechecks = [row for row in trace.events if row["kind"] == "retained_example_rechecked"]
    assert not rechecks, "The ordinary caller's original check list excludes this new test"
    submitted_notices = [row for row in trace.events
                         if row["kind"] == "request_submitted" and example.SUBMISSION_KEY in row]
    assert submitted_notices, {"check_rows": actual_checks, "rechecks": rechecks}
    if partial_product:
        assert any(b"earlier product revision" in wire and b"current product is unknown" in wire
                   for wire in trace.requests)
    attested = {row["event_id"] for row in submitted_notices}
    assert any(row["kind"] == "response_received" and row["transport_attempt_id"] in attested
               and row.get("retained_example_accepted") is True
               for row in trace.events)
    assert any(b"Changed test coverage (advisory)" in request for request in trace.requests)
    assert not any(row["kind"] == "retained_example_delivered" for row in trace.events)
