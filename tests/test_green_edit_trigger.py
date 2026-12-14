"""An automatic check may outlive the edit that requested it."""

import pytest
import test_green_revalidation_pair as pair
from kernel_continuation_evidence import binding_versions
from kernel_verdict import SATISFIED

rt = pair.rt


def _events(runtime, kind):
    return [event for event in runtime.journal.events if event["kind"] == kind]


def _edit(runtime):
    return {"kind": "edit", "result_class": "APPLIED", "receipt_id": "trigger",
            **runtime.continuation.lineage()}


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("issue", [
    "continuation_id", "continuation_effect_id", "continuation_dispatch_ref",
    "partial", "prior_action", "prior_copy", "matching",
])
def test_automatic_refresh_matches_the_triggering_edit(rt, issue, defer):
    original = _edit(rt)
    if issue == "partial":
        original.pop("continuation_dispatch_ref")
    elif issue.startswith("continuation_"):
        original[issue] = "earlier"
    elif issue == "prior_action":
        original["continuation_effect_id"] = "earlier"
    rt.journal.emit("action_receipt", receipt=original)
    trigger = dict(original)
    if issue == "prior_action":
        trigger = {"receipt_id": "trigger", "kind": "edit", "result_class": "APPLIED"}
    if issue == "prior_copy":
        trigger["continuation_effect_id"] = "earlier"
    effect = rt.continuation.engine.state.effects["e"]
    if defer:
        effect.status = "pending"
    rt._run_auto_verify(trigger, expected_intention_id="i", expected_effect_id="e",
                        expected_selectors=pair.SELECTORS, defer_revalidation=defer)
    if defer:
        assert rt._auto_verify_deferred_edit and not rt.refresh_green_revalidation_before_terminal()
        effect.status = "applied"
        rt._run_deferred_auto_verify_after_close({"continuation_effect_id": "e"})

    # The check itself remains valid and all of its public evidence survives.
    assert rt.public_test_verdict().state == SATISFIED
    assert len(_events(rt, "auto_verify_completed")) == 1
    assert not _events(rt, "auto_verify_failed")
    [test] = _events(rt, "test_subprocess_completed")
    saved = rt.continuation.engine.state.intentions["i"]
    if issue == "matching":
        assert saved.evidence_refs == [test["event_id"]]
        assert not saved.stale_dependencies
        assert rt._auto_verify_deferred_edit is None
    else:
        assert not saved.evidence_refs and saved.stale_dependencies
        assert not _events(rt, "continuation_green_revalidated")
        [denied] = _events(rt, "continuation_green_revalidation_rejected")
        assert denied["reason"] == "receipt_pair_mismatch"
        assert bool(rt._auto_verify_deferred_edit) == defer


def _harness(revision):
    return {**pair.CURRENT, "harness_files": {"tests/test_public.py": revision},
            "test_harness_revision": revision}


def test_ordinary_refresh_accepts_a_new_stable_harness_on_the_same_effect(rt):
    trigger = _edit(rt)
    rt.journal.emit("action_receipt", receipt=trigger)
    for rev in ("a", "b"):
        current = _harness(rev)
        rt.binding = lambda current=current: dict(current)
        rt._run_auto_verify(trigger)
        start = _events(rt, "auto_verify_started")[-1]
        test = _events(rt, "test_subprocess_completed")[-1]
        assert start["binding"] == test["binding"] == test["after_binding"] == rt.binding()
        assert test["continuation_effect_id"] == "e"
        saved = rt.continuation.engine.state.intentions["i"]
        assert saved.dependencies == binding_versions(current)
        assert saved.evidence_refs[-1] == test["event_id"]

    old, new = rt.test_receipts
    assert old["event_id"] != new["event_id"]
    assert not rt.continuation.revalidate_from_green_receipt(old["receipt_id"], "e")
    rt.binding = lambda: _harness("a")
    assert not rt.continuation.revalidate_from_green_receipt(new["receipt_id"], "e")
    assert len(_events(rt, "continuation_green_revalidated")) == 2
