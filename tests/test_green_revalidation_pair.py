"""The provider receipt names exactly one trusted native host observation."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from kernel_continuation_evidence import HostEvidence, binding_versions
from kernel_continuation_runtime import LiveContinuation
from kernel_continuation_state import ContinuationState, Effect, Intention, transition
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_verdict import SATISFIED, evaluate_required_tests

SELECTORS = ("tests/test_public.py", "tests/test_other.py")
CURRENT = {"product_revision": "current"}
OLD = {"product_revision": "old"}


class Journal:
    task_id = "green-pair"
    run_id = "offline"

    def __init__(self):
        self.events = []
        self.evidence = HostEvidence(self.run_id)

    def emit(self, kind, **fields):
        sequence = len(self.events) + 1
        event = {"kind": kind, "event_id": f"host-{sequence}", "sequence": sequence,
                 "run_id": self.run_id, **deepcopy(fields)}
        self.events.append(event)
        self.evidence.observe(event)
        return event


class Engine:
    """Exercise the native evidence and state transition with an applied edit."""

    def __init__(self, journal):
        self._evidence = journal.evidence
        intention = Intention("i", None, "fix", "verify", binding_versions(OLD), 1, 1, 3,
                              acceptance={"selectors": list(SELECTORS)}, phase="active",
                              stale_dependencies=["workspace"])
        effect = Effect("e", "i", "edit", binding_versions(OLD), False, tool="edit",
                        status="applied", dispatch_ref="dispatch")
        self.state = ContinuationState(active_id="i", intentions={"i": intention}, effects={"e": effect})

    def apply(self, operation, **fields):
        data = {"now_us": 2, **fields}
        self._evidence.validate(self.state, operation, data)
        self.state = transition(self.state, operation, data)


@pytest.fixture
def rt(tmp_path):
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = SimpleNamespace(root=tmp_path, current_step=2, f2p_ids=SELECTORS,
                                    receipt=lambda *a, **k: None)
    runtime.journal = Journal()
    runtime.test_receipts = []
    runtime.binding = lambda: dict(CURRENT)
    runtime.public_test_verdict = lambda: evaluate_required_tests(
        runtime.binding(), SELECTORS, runtime.test_receipts)
    live = LiveContinuation.__new__(LiveContinuation)
    live.runtime, live.journal = runtime, runtime.journal
    live.engine = Engine(runtime.journal)
    live.dispatch = {"continuation_id": "i", "event_id": "dispatch"}
    live.effect_id = "e"
    runtime.continuation = live
    runtime.stateframe_green_revalidate_mode = runtime.auto_verify_mode = "on"
    runtime._auto_verify_running = False
    runtime._unit_policy = runtime._auto_verify_deferred_edit = None
    runtime.auto_verify_runner = lambda selectors: {"exit_code": 0, "observation": "passed"}

    def observe(selectors=SELECTORS, exit_code=0, binding=CURRENT, **_kwargs):
        event = runtime.journal.emit(
            "test_subprocess_completed", producer="test_subprocess", selectors=list(selectors),
            selector_scope=list(selectors), binding=binding, after_binding=binding,
            binding_stable=True, exit_code=exit_code, **live.lineage())
        runtime._record_test_completion_receipt(event, ())

    runtime.test_observation = observe
    return runtime


def _resolve(rt, reference, **overrides):
    fields = {"selectors": SELECTORS, "intention_id": "i", **overrides}
    return rt.continuation.revalidate_from_green_receipt(reference, "e", **fields)


def _check_success(rt, host_id):
    item = rt.continuation.engine.state.intentions["i"]
    assert item.dependencies == binding_versions(CURRENT)
    assert item.evidence_refs == [host_id] and not item.stale_dependencies
    [row] = [e for e in rt.journal.events if e["kind"] == "continuation_green_revalidated"]
    assert row["receipt_ref"] == host_id


@pytest.mark.parametrize("defer", [False, True])
def test_automatic_verification_resolves_provider_to_host_event(rt, defer):
    if defer:
        rt.continuation.engine.state.effects["e"].status = "pending"
    args = ({"defer_revalidation": True, "expected_intention_id": "i",
             "expected_effect_id": "e", "expected_selectors": SELECTORS} if defer else {})
    rt._run_auto_verify({"receipt_id": "edit", "result_class": "APPLIED"}, **args)
    assert not [e for e in rt.journal.events if e["kind"] == "auto_verify_failed"]
    [row] = rt.test_receipts
    wire_id, host_id = row["receipt_id"], row["event_id"]
    assert host_id != wire_id
    assert rt.public_test_verdict().state == SATISFIED
    assert rt.public_test_verdict().trusted_receipts[0].receipt_id == host_id
    if defer:
        assert rt._auto_verify_deferred_edit["test_receipt_id"] == wire_id
        assert not rt.refresh_green_revalidation_before_terminal()
        rt.continuation.engine.state.effects["e"].status = "applied"
        rt._run_deferred_auto_verify_after_close({"continuation_effect_id": "e"})
        assert rt._auto_verify_deferred_edit is None
    _check_success(rt, host_id)
    assert row["receipt_id"] == wire_id


@pytest.mark.parametrize("only", ["event_id", "receipt_id"])
def test_legacy_single_host_key(rt, only):
    rt.test_observation()
    [row] = rt.test_receipts
    host_id = row["event_id"]
    row.pop("receipt_id" if only == "event_id" else "event_id")
    row[only] = host_id
    assert _resolve(rt, host_id)
    _check_success(rt, host_id)


@pytest.mark.parametrize("issue", [
    "wrong_id", "older", "ambiguous_provider", "ambiguous_host", "cross_alias",
    "wrong_event", "no_event", "missing_wire", "red", "stale", "unstable", "untrusted",
    "pending", "foreign_owner", "wrong_intent", "wrong_effect", "wrong_dispatch",
    "wrong_selectors", "stale_scope", "out_of_order", "swapped_sequence", "duplicate_verdict",
])
def test_alias_does_not_create_authority(rt, issue):
    if issue == "older":
        rt.test_observation()
    rt.test_observation(exit_code=1 if issue == "red" else 0,
                        binding=OLD if issue == "stale" else CURRENT)
    state = rt.continuation.engine.state
    row = rt.test_receipts[-1]
    ref = row["receipt_id"]
    args = {}
    if issue == "wrong_id":
        ref = "absent"
    elif issue == "older":
        ref = rt.test_receipts[0]["receipt_id"]
    elif issue == "ambiguous_provider":
        rt.test_receipts.insert(0, dict(row, event_id="other"))
    elif issue == "ambiguous_host":
        rt.test_receipts.insert(0, dict(row, receipt_id="other"))
    elif issue == "cross_alias":
        rt.test_receipts.insert(0, dict(row, receipt_id=row["event_id"], event_id="other"))
    elif issue == "wrong_event":
        row["event_id"] = "wrong"
    elif issue == "no_event":
        row["event_id"] = None
    elif issue == "missing_wire":
        ref = row["event_id"]
        row["receipt_id"] = ""
    elif issue == "unstable":
        row["binding_stable"] = False
    elif issue == "untrusted":
        row["producer"] = "tool"
    elif issue == "pending":
        state.effects["e"].status = "pending"
    elif issue == "foreign_owner":
        state.effects["e"].intention_id = "other"
    elif issue == "wrong_intent":
        row["continuation_id"] = "other"
        args["intention_id"] = "other"
    elif issue == "wrong_effect":
        row["continuation_effect_id"] = "other"
    elif issue == "wrong_dispatch":
        row["continuation_dispatch_ref"] = "other"
    elif issue == "wrong_selectors":
        args["selectors"] = SELECTORS[:1]
    elif issue == "stale_scope":
        row["selector_scope"] = [SELECTORS[0]]
    elif issue == "out_of_order":
        row["selectors"].reverse()
        args["selectors"] = tuple(reversed(SELECTORS))
    elif issue == "swapped_sequence":
        row["sequence"] += 1
    elif issue == "duplicate_verdict":
        verdict = rt.public_test_verdict()
        verdict = replace(verdict, trusted_receipts=verdict.trusted_receipts * 2)
        rt.public_test_verdict = lambda: verdict
    before = deepcopy(state)
    assert not _resolve(rt, ref, **args)
    assert rt.continuation.engine.state == before
    assert rt.journal.events[-1]["kind"] == "continuation_green_revalidation_rejected"


def test_pending_alias_cannot_follow_a_newer_equal_green(rt):
    rt.test_observation()
    old = rt.test_receipts[-1]
    rt._auto_verify_deferred_edit = {
        "test_receipt_id": old["receipt_id"], "effect_id": "e",
        "intention_id": "i", "selectors": SELECTORS}
    rt.test_observation()
    newest = rt.test_receipts[-1]
    assert newest["receipt_id"] != old["receipt_id"]
    assert rt.public_test_verdict().trusted_receipts[0].receipt_id == newest["event_id"]
    assert not rt.refresh_green_revalidation_before_terminal()
    assert rt._auto_verify_deferred_edit["test_receipt_id"] == old["receipt_id"]
    assert _resolve(rt, newest["receipt_id"])
    _check_success(rt, newest["event_id"])


def test_ordinary_runner_must_match_actual_ordered_selector_request(rt):
    observe = rt.test_observation

    def wrong_order(selectors, *args, **kwargs):
        observe(list(reversed(selectors)), *args, **kwargs)

    rt.test_observation = wrong_order
    rt._run_auto_verify({"receipt_id": "edit", "result_class": "APPLIED"})
    assert rt.public_test_verdict().state == SATISFIED
    assert rt.continuation.engine.state.intentions["i"].stale_dependencies
    assert any(e["kind"] == "continuation_green_revalidation_rejected" for e in rt.journal.events)


@pytest.mark.parametrize("case", ["unavailable", "drift", "prior_attempt", "other_event"])
def test_unavailable_current_binding_or_durable_identity_fails_closed(rt, case):
    if case == "other_event":
        rt.test_observation()
        other = rt.test_receipts.pop()
    rt.test_observation()
    [row] = rt.test_receipts
    if case == "other_event":
        row["receipt_id"] = other["event_id"]
    elif case == "prior_attempt":
        rt.continuation.engine.state.effects["e"].intent_sequence = row["sequence"]
    else:
        verdict = rt.public_test_verdict()
        rt.public_test_verdict = lambda: verdict
        initial = [CURRENT]

        def binding():
            if initial:
                return initial.pop()
            if case == "unavailable":
                raise OSError("binding unavailable")
            return OLD

        rt.binding = binding
    assert not _resolve(rt, row["receipt_id"])
    assert rt.continuation.engine.state.intentions["i"].stale_dependencies
