from __future__ import annotations

from types import SimpleNamespace

import kernel_post_green_menu
import pytest
from kernel_completion_disposition import V2Disposition
from kernel_stateframe_runtime import StateFrameRuntime

SELECTORS = ("tests/test_r1.py", "tests/test_r2.py")


def _runtime(tmp_path, *, blockers=(), advisories=()):
    root = tmp_path / "workspace"
    root.mkdir()
    binding = {"product_revision": "current"}
    receipts = [
        {
            "producer": "test_subprocess",
            "receipt_id": f"receipt-{index}",
            "selectors": [selector],
            "binding": binding,
            "after_binding": binding,
            "binding_stable": True,
            "exit_code": 0,
            "sequence": index,
        }
        for index, selector in enumerate(SELECTORS, start=1)
    ]
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = SimpleNamespace(
        root=root, f2p_ids=list(SELECTORS), task_row={}, current_step=1)
    runtime.progress_guard = False
    runtime.disposition_v2 = False
    runtime.stateframe_host_closure_mode = "on"
    runtime.stateframe_first_green_disclosure_mode = "off"
    runtime.stateframe_readiness_authority_mode = "on"
    runtime.stateframe_get_sure_mode = "off"
    runtime.stateframe_green_coherence_mode = "off"
    runtime.conclusion_cache_mode = "off"
    runtime.continuation = None
    runtime.test_receipts = receipts
    runtime.verdict_identity_provider = None
    runtime.binding = lambda: binding
    runtime.journal = SimpleNamespace(emit=lambda *_args, **_kwargs: None)
    runtime._readiness_request_decision = SimpleNamespace(
        blockers=tuple(blockers),
        advisory=tuple(advisories),
        repairable_advisories=tuple(
            row for row in advisories if row.get("repairable")),
    )
    return runtime


def _stabilize_post_green_state(monkeypatch):
    monkeypatch.setattr(kernel_post_green_menu, "pending_verification", lambda _runtime: False)
    monkeypatch.setattr(kernel_post_green_menu, "note_reused_verification",
                        lambda *_args: False)


def test_current_r1_proof_reuses_while_r2_blocker_stays_open(tmp_path, monkeypatch):
    _stabilize_post_green_state(monkeypatch)
    runtime = _runtime(tmp_path, blockers=({"check_id": SELECTORS[1]},))

    r1_result = runtime.redundant_verification(SELECTORS[0])
    r2_result = runtime.redundant_verification(SELECTORS[1])

    assert r1_result is not None
    assert r2_result is None


def test_current_proof_does_not_reuse_for_its_own_open_blocker(tmp_path, monkeypatch):
    _stabilize_post_green_state(monkeypatch)
    runtime = _runtime(tmp_path, blockers=({"check_id": SELECTORS[0]},))

    assert runtime.redundant_verification(SELECTORS[0]) is None


def test_current_proof_does_not_reuse_for_its_own_open_advisory(tmp_path, monkeypatch):
    _stabilize_post_green_state(monkeypatch)
    runtime = _runtime(
        tmp_path,
        advisories=({"check_id": SELECTORS[0], "repairable": False},),
    )

    assert runtime.redundant_verification(SELECTORS[0]) is None


def test_current_r1_proof_reuses_while_r2_advisory_stays_open(tmp_path, monkeypatch):
    _stabilize_post_green_state(monkeypatch)
    runtime = _runtime(
        tmp_path,
        advisories=({"check_id": SELECTORS[1], "repairable": True},),
    )

    assert runtime.redundant_verification(SELECTORS[0]) is not None


@pytest.fixture(params=(False, True), ids=("progress-guard", "disposition"))
def clarity_runtime(tmp_path, monkeypatch, request):
    monkeypatch.setenv("KERNEL_INTERVENTIONS", "1")
    runtime = _runtime(tmp_path)
    runtime.stateframe_host_closure_mode = "off"
    runtime.frame_clarity_mode = "on"
    runtime.progress_guard = True
    runtime.disposition_v2 = request.param
    runtime.v2_disposition = V2Disposition() if request.param else None
    return runtime


@pytest.mark.parametrize("blockers", [(), ({"check_id": "independent-obligation"},)])
def test_reused_public_pass_does_not_decide_independent_work(clarity_runtime, blockers):
    runtime = clarity_runtime
    decision = runtime._readiness_request_decision
    decision.blockers = blockers
    feedback = runtime.redundant_verification("")

    assert feedback.splitlines() == [
        "verification_result REUSED_PASS",
        "verification_scope requested_public_tests",
        "new_evidence NONE",
    ]
    assert decision.blockers == blockers
    assert runtime._readiness_request_decision is decision
    if runtime.disposition_v2:
        assert "second identical" in runtime.redundant_verification("")
        assert "STALLED" in runtime.redundant_verification("")


def test_other_selectors_are_outside_the_request_even_if_already_green(clarity_runtime):
    runtime = clarity_runtime
    runtime.owner.f2p_ids.extend([SELECTORS[1], "tests/test_café.py"])
    feedback = runtime.redundant_verification(SELECTORS[0])

    assert feedback.splitlines() == [
        "verification_result REUSED_PASS",
        "verification_scope requested_public_tests",
        "new_evidence NONE",
        'public_selectors_outside_request ["tests/test_r2.py", "tests/test_café.py"]',
    ]


def test_reuse_requires_a_current_public_pass(clarity_runtime):
    runtime = clarity_runtime
    runtime.test_receipts[0]["exit_code"] = 1
    assert runtime.redundant_verification("") is None
    runtime.test_receipts[0]["exit_code"] = 0
    runtime.binding = lambda: {"product_revision": "changed"}
    assert runtime.redundant_verification("") is None
