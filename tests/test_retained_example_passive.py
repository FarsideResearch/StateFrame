"""Historical assertion evidence never asserts an unchecked current failure."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import kernel_retained_example as example
import pytest
from kernel_check_receipts import _execution_receipt_id
from kernel_measurement import digest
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
    make_runtime,
)


def _native_receipt(template, execution_id, *, revision=REVISION, node=NODE):
    return {**template, "revision": revision, "selector_scope": [node], "execution_id": execution_id,
            "receipt_id": _execution_receipt_id(execution_id)}


def test_observation_joins_by_exact_execution_even_after_another_completion():
    runtime, binding = make_runtime()
    other = _native_receipt(PASS, "other")
    runtime.test_receipts.append(completion(binding, other))
    example.observe(runtime, NODE, binding, RED, FAIL)
    assert runtime._retained_example.execution_id == FAIL["execution_id"]


@pytest.mark.parametrize("mismatch", ["context", "source", "exit", "duplicate", "partial", "mixed"])
def test_observation_declines_conflicting_execution_evidence(mismatch):
    runtime, binding = make_runtime()
    receipt = dict(FAIL)
    if mismatch == "context":
        binding["harness_files"]["tests/conftest.py"] = NEW
    elif mismatch == "source":
        binding["harness_files"][PATH] = NEW
    elif mismatch == "exit":
        runtime.test_receipts[0]["exit_code"] = 0
    elif mismatch == "duplicate":
        runtime.test_receipts.append(deepcopy(runtime.test_receipts[0]))
    elif mismatch == "partial":
        receipt.pop("execution_complete")
    elif mismatch == "mixed":
        receipt["failure_phases"] = ["CALL", "TEARDOWN"]
    example.observe(runtime, NODE, binding, RED, receipt)
    assert not hasattr(runtime, "_retained_example")


@pytest.mark.parametrize("removed", [False, True])
def test_historical_notice_fits_only_when_the_earlier_test_is_changed_or_gone(removed):
    runtime, binding = make_runtime()
    example.observe(runtime, NODE, binding, RED, FAIL)
    for edit in range(3):
        binding["product_revision"] = digest(("later product", edit))
        assert example._offer(runtime) is None
    if removed:
        binding["harness_files"].pop(PATH)
    else:
        binding["harness_files"][PATH] = NEW
    _, message = example._offer(runtime)
    assert REVISION in message
    assert "current product is unknown" in message
    assert ("absent from the current test inventory" if removed else "test file has changed") in message
    assert "failed on this product" not in message


@pytest.mark.parametrize("repair", [False, True])
def test_only_an_exact_pass_in_the_original_context_clears_evidence(repair):
    runtime, binding = make_runtime()
    example.observe(runtime, NODE, binding, RED, FAIL)
    binding["product_revision"] = digest("later product")
    actual_binding = deepcopy(binding)
    if not repair:
        actual_binding["authorization_scope"] = "other caller"
    passed = _native_receipt(PASS, "later green", revision=binding["product_revision"])
    runtime.test_receipts.append(completion(actual_binding, passed))
    example.observe(runtime, NODE, actual_binding, GREEN, passed)
    binding["harness_files"][PATH] = NEW
    assert (example._offer(runtime) is None) is repair


def test_red_repeats_leave_the_delivery_latch_and_expired_examples_allow_a_new_node():
    runtime, binding = make_runtime()
    runtime.owner = SimpleNamespace(current_step=0)
    example.observe(runtime, NODE, binding, RED, FAIL)
    original = runtime._retained_example
    runtime._example_deliveries = ("accepted",)
    repeated = _native_receipt(FAIL, "same red")
    runtime.test_receipts.append(completion(binding, repeated))
    example.observe(runtime, NODE, binding, RED, repeated)
    assert runtime._retained_example == original
    assert runtime._example_deliveries == ("accepted",)
    binding["harness_files"][PATH] = NEW
    assert example._offer(runtime) is None
    runtime._example_deliveries = ()
    runtime.owner.current_step = 8
    assert example._offer(runtime) is not None
    runtime.owner.current_step += 1
    assert example._offer(runtime) is None
    node = PATH + "::test_other"
    fresh = _native_receipt(FAIL, "distinct red", node=node)
    runtime.test_receipts.append(completion(binding, fresh, step=runtime.owner.current_step))
    report = {"complete": True, "outcomes": {node: "failed"}, "failures": {node: RED["failures"][NODE]}}
    example.observe(runtime, node, binding, report, fresh)
    assert runtime._retained_example.node == node
    assert runtime._example_deliveries == ()


def test_passive_wire_after_product_edit_and_test_rewrite(tmp_path, monkeypatch):
    import enginecheck
    from test_jit_wire_delivery_e2e import _step
    from test_witness_decoupled_loop import _scenario

    monkeypatch.delenv("KERNEL_CONTINUATION_RESTART", raising=False)
    monkeypatch.delenv("STATEFRAME_TRUE_RESUME", raising=False)
    path = "tests/test_negative.py"
    node = path + "::test_negative"
    steps = [
        _step("file_create", path=path, content=(
            "from pkg.core import add\n\ndef test_negative():\n    assert add(-2, 3) == 1\n")),
        _step("run_tests", target=node),
        _step("str_replace", path=path, old_str="assert add(-2, 3) == 1", new_str="assert add(2, 3) == 5"),
        _step("str_replace", path="pkg/core.py", old_str="return abs(a) + b + 1", new_str="return abs(a) + b"),
        _step("read", path="pkg/core.py"),
        _step("str_replace", path="pkg/core.py", old_str="return abs(a) + b", new_str="return a + b"),
        _step("done", summary="Preserved arithmetic addition for negative inputs."),
    ]
    scenario = _scenario(tmp_path, steps, starter="return abs(a) + b + 1", profile_switches={
        "STATEFRAME_SPEC_WITNESSES": "off",
        "STATEFRAME_TESTMAKER": "off",
        "STATEFRAME_SITE_FACTS": "on",
        "STATEFRAME_ROW_ROLE": "on",
        "STATEFRAME_VISIBLE_NO_BREAK": "on",
        "STATEFRAME_VISIBLE_REFRESH": "on",
    })
    trace = enginecheck.run(scenario, tmp_path / "scripted")
    observed, = [row for row in trace.events if row["kind"] == "retained_example_observed"]
    assert observed["node"] == node
    assert not any(row["kind"] == "retained_example_rechecked" for row in trace.events)
    submitted = [row for row in trace.events if example.SUBMISSION_KEY in row and row["kind"] == "request_submitted"]
    assert len(submitted) == 1
    assert any(row["kind"] == "response_received" and row["transport_attempt_id"] == submitted[0]["event_id"]
               for row in trace.events)
