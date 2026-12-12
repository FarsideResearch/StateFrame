"""A check that could not run (exit 126/127, environment result) is never a red check for the completion skeptic.

12-10: d170e7f2 put the skeptic on the done-is-submit path; on a host whose check sandbox lacks python
(exit 126 "no test ran") it refused done with "conflicts with a recorded red check", where 0.12.8 finished.
"""
from __future__ import annotations

from types import SimpleNamespace

import kernel_v46_mechanism_wiring as wiring
import pytest


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("STATEFRAME_DETREASON_SKEPTIC", "on")


def _runtime(*, last_exit, receipts=()):
    events: list[dict] = []
    runtime = SimpleNamespace(
        journal=SimpleNamespace(emit=lambda kind, **f: events.append({"kind": kind, **f})),
        binding=lambda: {"product_revision": "r1"},
        owner=SimpleNamespace(last_test_exit=last_exit, current_step=4, fn=None),
        test_receipts=tuple(receipts),
    )
    return runtime, events


@pytest.mark.parametrize("last_exit,receipts", [
    (126, ()),
    (127, ()),
    (None, ({"result_class": "ENVIRONMENT_BLOCKED", "exit_code": 126, "binding": {"product_revision": "r1"}},)),
    (None, ({"status": "HOST_REFUSED", "exit_code": 1, "binding": {"product_revision": "r1"}},)),
])
def test_environment_error_does_not_refuse_done_and_is_disclosed(last_exit, receipts):
    runtime, events = _runtime(last_exit=last_exit, receipts=receipts)
    assert wiring.skeptic_before_completion(runtime, True) is None
    fired = [e for e in events if e["kind"] == "skeptic_fired"]
    assert fired and fired[-1]["payload"]["red_evidence"] is False
    assert fired[-1]["payload"]["environment_inconclusive"] is True
    assert "could not run" in getattr(runtime, "_v46_mechanism_notice", "")


def test_a_real_red_check_still_refuses_done():
    runtime, events = _runtime(last_exit=1)
    finding = wiring.skeptic_before_completion(runtime, True)
    assert finding is not None and finding["finding"] == "completion claim conflicts with a recorded red check"
    fired = [e for e in events if e["kind"] == "skeptic_fired"]
    assert fired[-1]["payload"]["environment_inconclusive"] is False


@pytest.mark.parametrize("receipt", [
    {"result_class": "FAIL", "exit_code": 127, "binding": {"product_revision": "r1"}},
    {"status": "RED", "exit_code": 126, "binding": {"product_revision": "r1"}},
])
def test_a_classified_red_receipt_with_exit_127_or_126_stays_red(receipt):
    # The receipt's class wins: a project script exiting 127 for its own reasons is a real red check.
    runtime, events = _runtime(last_exit=None, receipts=(receipt,))
    finding = wiring.skeptic_before_completion(runtime, True)
    assert finding is not None and finding["finding"] == "completion claim conflicts with a recorded red check"


@pytest.mark.parametrize("receipt", [
    # 12-10 live shape: an older field still says RED, the canonical outcome says the check could not run.
    {"kind": "test", "outcome": "ENVIRONMENT", "result_class": "RED", "status": "HOST_REFUSED", "exit_code": 126,
     "binding": {"product_revision": "r1"}},
    {"kind": "test", "outcome": "ENVIRONMENT", "result_class": "RED", "status": "UNKNOWN", "exit_code": 126,
     "binding": {"product_revision": "r1"}},
    {"kind": "test_subprocess_completed", "outcome": "ENVIRONMENT", "status": "UNKNOWN", "exit_code": 126,
     "binding": {"product_revision": "r1"}},
])
def test_canonical_environment_outcome_wins_over_a_stale_red_class(receipt):
    unknown = {"kind": "test", "outcome": "UNKNOWN", "result_class": "UNKNOWN", "status": "UNKNOWN",
               "exit_code": None, "binding": {"product_revision": "r1"}}
    runtime, events = _runtime(last_exit=None, receipts=(receipt, unknown))
    assert wiring.skeptic_before_completion(runtime, True) is None
    fired = [e for e in events if e["kind"] == "skeptic_fired"]
    assert fired[-1]["payload"]["red_evidence"] is False
    assert fired[-1]["payload"]["environment_inconclusive"] is True


def test_behavior_fail_outcome_stays_red_whatever_the_exit_code():
    receipt = {"kind": "test", "outcome": "BEHAVIOR_FAIL", "exit_code": 127, "binding": {"product_revision": "r1"}}
    runtime, _events = _runtime(last_exit=None, receipts=(receipt,))
    finding = wiring.skeptic_before_completion(runtime, True)
    assert finding is not None and finding["finding"] == "completion claim conflicts with a recorded red check"
