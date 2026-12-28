"""Changed test contents cannot prove the earlier failure resolved."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import kernel_retained_example as mod
import pytest
from kernel_check_receipts import _execution_receipt_id
from kernel_measurement import digest
from kernel_pilot import ParentBudgetExhausted

PATH = "tests/test_prefs.py"
NODE = PATH + "::test_merge"
OLD = "sha256:" + "a" * 64
NEW = "sha256:" + "b" * 64
RED = {"complete": True, "outcomes": {NODE: "failed"},
       "failures": {NODE: ["AssertionError: assert 7 == 0", PATH, 4]}}
GREEN = {"complete": True, "outcomes": {NODE: "passed"}}
REVISION = digest("product")
_EXECUTION = "check-execution:retained-example"
FAIL = {"outcome": "BEHAVIOR_FAIL", "reached_observation": True, "failure_phase": "OBSERVATION",
        "revision": REVISION,
        "execution_complete": True, "selector_scope": [NODE], "execution_id": _EXECUTION,
        "receipt_id": _execution_receipt_id(_EXECUTION)}
PASS = {**FAIL, "outcome": "PASS", "execution_id": _EXECUTION + "-pass",
        "receipt_id": _execution_receipt_id(_EXECUTION + "-pass")}


def completion(binding, receipt=FAIL, *, step=0):
    return {"binding_stable": True, "binding": deepcopy(binding), "selector_scope": receipt["selector_scope"],
            "canonical_check_execution_ids": [receipt["execution_id"]],
            "canonical_check_receipt_ids": [receipt["receipt_id"]],
            "exit_code": int(receipt["outcome"] == "BEHAVIOR_FAIL"), "step": step}


def make_runtime():
    binding = {"harness_files": {PATH: OLD}, "product_revision": REVISION,
               "environment_revision": "env", "authorization_scope": "owner",
               "tenant_identity": "tenant", "policy_identity": "policy"}
    runtime = SimpleNamespace(
        _row_role_parent_binding={"product_files": {"prefs.py": "original"}},
        binding=lambda: binding, journal=Mock(),
        test_receipts=[completion(binding)])
    return runtime, binding


def notice(monkeypatch, runtime):
    import kernel_wire_delivery

    sent = []
    monkeypatch.setattr(kernel_wire_delivery, "carry",
                        lambda name, text, **kw: sent.append((name, text, kw)))
    mod.queue(runtime, "request")
    return sent


def test_only_replacement_on_observed_product_reports_changed_coverage(monkeypatch):
    runtime, binding = make_runtime()
    mod.observe(runtime, NODE, binding, RED, FAIL)
    assert not notice(monkeypatch, runtime)
    binding["harness_files"][PATH] = NEW
    runtime.test_receipts.append(completion(binding, PASS))
    mod.observe(runtime, NODE, binding, GREEN, PASS)
    [(name, text, kwargs)] = notice(monkeypatch, runtime)
    assert name == "retained_example" and kwargs["request_id"] == "request"
    assert "assert 7 == 0" in text and "advisory" in text
    assert runtime.test_receipts[0]["binding_stable"] is True
    binding["product_revision"] = digest("product B")
    [(_, historical, _)] = notice(monkeypatch, runtime)
    assert "earlier product revision" in historical and "current product is unknown" in historical


@pytest.mark.parametrize("alter", ["environment", "neighbor", "original", "exact_pass"])
def test_changed_scope_unrelated_harness_and_real_pass(monkeypatch, alter):
    runtime, binding = make_runtime()
    if alter == "original":
        runtime._row_role_parent_binding["harness_files"] = {PATH: OLD}
    mod.observe(runtime, NODE, binding, RED, FAIL)
    if alter == "exact_pass":
        runtime.test_receipts.append(completion(binding, PASS))
        mod.observe(runtime, NODE, binding, GREEN, PASS)
    if alter == "environment":
        binding["environment_revision"] = "other"
    if alter == "neighbor":
        binding["harness_files"]["tests/conftest.py"] = "other"
    binding["harness_files"][PATH] = NEW
    assert not notice(monkeypatch, runtime)


@pytest.mark.parametrize("detail", [
    {"complete": False}, {"outcomes": {NODE: "skipped"}},
    {"outcomes": {NODE: "failed", NODE + "_extra": "passed"}}, {"failures": {}},
    {"failures": {NODE: ["ImportError: missing", PATH, 4]}},
])
def test_incomplete_or_different_evidence_is_not_armed(detail):
    runtime, binding = make_runtime()
    mod.observe(runtime, NODE, binding, {**RED, **detail}, FAIL)
    assert not hasattr(runtime, "_retained_example")


@pytest.mark.parametrize("change", [
    {"binding_stable": False}, {"selector_scope": [PATH]}, {"replay_green_injected": True},
    {"canonical_check_execution_ids": ["stale"]}, {"canonical_check_receipt_ids": ["stale"]},
])
def test_unsupported_receipts(change):
    runtime, binding = make_runtime()
    runtime.test_receipts[0].update(change)
    mod.observe(runtime, NODE, binding, RED, FAIL)
    assert not hasattr(runtime, "_retained_example")


@pytest.mark.parametrize("phases", (["SETUP"], ["CALL","TEARDOWN"], None))
def test_private_recheck_never_promotes_setup_or_ambiguous_failures(phases, tmp_path, monkeypatch):
    from test_retained_example_active import EXECUTION, child_report

    runtime, binding = make_runtime()
    runtime._example_recheck = mod.Recheck(NODE, deepcopy(binding), 0, tmp_path, admitted=True)
    monkeypatch.setattr(mod.Recheck, "source_matches", lambda _check: True)
    mod.capture(runtime, RED, binding, code=1, child={**child_report(), "failure_phases": phases},
                execution_id=EXECUTION)
    assert not hasattr(runtime, "_example_result")


def test_changing_binding_during_execution_declines_observation(tmp_path):
    from test_retained_example_active import EXECUTION, child_report

    runtime, binding = make_runtime()
    runtime._example_recheck = mod.Recheck(NODE, deepcopy(binding), 0, tmp_path, admitted=True)
    runtime.binding = lambda: {**binding, "product_revision": "vC"}
    mod.capture(runtime, RED, binding, code=1, child=child_report(), execution_id=EXECUTION)
    assert not hasattr(runtime, "_example_result")


def test_budget_and_stop():
    parent = SimpleNamespace(deadline=70, limits={"tests":4,"tool_work":8,"total":15},
                             used={"tool_work":0,"tests":0,"total":5})
    assert mod._headroom(parent, 10)
    assert not mod._headroom(parent, 66)
    parent.used["tests"] = 2
    assert not mod._headroom(parent, 10)
    with pytest.raises(ParentBudgetExhausted):
        mod.advisory(Mock(side_effect=ParentBudgetExhausted("tool_work")))


@pytest.mark.parametrize("admit, seconds, charged", [(False, 60, False), (True, 10, False), (True, 90, True)])
def test_check_is_charged_and_closure_headroom_is_preserved(admit, seconds, charged):
    budget = Mock()
    budget.qualify_admission.return_value = admit
    budget._sandbox_seconds_remaining.return_value = seconds
    budget.charge_automatic_check.return_value = True
    assert mod._funded(budget, NODE, 1) is charged
    assert budget.charge_automatic_check.called is charged
    if charged:
        budget.charge_automatic_check.assert_called_once_with(selector=NODE)


def test_omitted_block_does_not_consume_delivery_allowance(monkeypatch):
    runtime, binding = make_runtime()
    mod.observe(runtime, NODE, binding, RED, FAIL)
    binding["harness_files"][PATH] = NEW
    offered, = notice(monkeypatch, runtime)
    assert not offered[2]["settle_at_submission"]
    assert "on_delivery" not in offered[2]
    assert runtime._example_deliveries == ()
