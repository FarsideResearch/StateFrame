"""An executed check can recover binding authority independently of its result."""
from types import SimpleNamespace

import pytest
from kernel_catalog import empty_catalog
from kernel_model_read_revisions import ModelReadRevisionLedger, revision_of
from kernel_stateframe_runtime import StateFrameRuntime
from kernel_verdict import VIOLATED, evaluate_required_tests

SELECTORS = ("tests/test_public.py",)


def _binding(product="product-after", harness="harness", environment="env", scope="work"):
    return {
        "product_revision": product,
        "test_harness_revision": harness,
        "environment_revision": environment,
        "authorization_scope": scope,
    }


def _check(sequence, *, stable, before=None, after=None, selectors=SELECTORS, **fields):
    binding = _binding() if after is None else after
    check_id = f"check-execution:{sequence}"
    return {
        "kind": "test",
        "producer": "test_subprocess",
        "sequence": sequence,
        "receipt_id": f"check-completion:{sequence}",
        "execution_id": check_id,
        "canonical_check_execution_ids": [check_id],
        "selectors": list(selectors),
        "selector_scope": list(selectors),
        "selector": ", ".join(selectors),
        "binding": binding if before is None else before,
        "after_binding": binding,
        "binding_stable": stable,
        "exit_code": 1,
        "outcome": "BEHAVIOR_FAIL",
        **fields,
    }


@pytest.fixture
def runtime(tmp_path):
    runtime = StateFrameRuntime.__new__(StateFrameRuntime)
    runtime.owner = SimpleNamespace(root=tmp_path, task_id="test-task", task_row={}, _receipts=[])
    runtime.binding = _binding
    runtime.catalog_projection = empty_catalog()
    runtime.test_receipts = [
        _check(2, stable=False, before=_binding(product="product-before")),
    ]
    return runtime


@pytest.mark.parametrize("project_before_recovery", [False, True], ids=["cold-replay", "live"])
def test_native_stable_red_receipt_resolves_only_binding(runtime, project_before_recovery):
    runtime.owner._receipts.append({
        "kind": "check",
        "host_admitted": True,
        "required_by": ["test-task"],
        "scope": "task",
        "selectors": list(SELECTORS),
        "product_revision": "product-after",
        "unknowns": [{"predicate": "check.result", "reason": "different missing check fact"}],
    })
    if project_before_recovery:
        assert [row.predicate for row in runtime._catalog_sync().blocking_unknowns()].count(
            "check.binding"
        ) == 1

    runtime.test_receipts.append(_check(3, stable=True))
    projection = runtime._catalog_sync()
    assert [row.predicate for row in projection.blocking_unknowns()] == ["check.result"]
    recovery = projection.change_records[-1]
    assert recovery.receipt_id == "check-completion:3"
    assert len(recovery.resolved_unknown_ids) == 1
    assert any(
        row.predicate == "check.result" and "check-completion:3" in row.receipt_refs
        and row.value["exit_code"] == 1
        for row in projection.assertion_records
    )
    assert evaluate_required_tests(_binding(), SELECTORS, runtime.test_receipts).state == VIOLATED


@pytest.mark.parametrize("mismatch", [
    "older", "alternate-selector", "alternate-product", "alternate-harness",
    "alternate-environment", "alternate-authorization", "alternate-task",
    "alternate-scope", "alternate-dependency", "untrusted", "incomplete",
    "wrong-before", "replayed-result",
])
def test_matching_native_check_boundary_is_required(runtime, mismatch):
    fields = {
        "older": {"sequence": 1},
        "alternate-selector": {"selectors": ("tests/other.py",)},
        "alternate-product": {"after": _binding(product="other")},
        "alternate-harness": {"after": _binding(harness="other")},
        "alternate-environment": {"after": _binding(environment="other")},
        "alternate-authorization": {"after": _binding(scope="other")},
        "alternate-task": {"required_by": ["other-task"]},
        "alternate-scope": {"scope": "other-scope"},
        "alternate-dependency": {"dependencies": [{"path": "dependency.py", "revision": "other"}]},
        "untrusted": {"actor": "model", "catalog_native_check_binding": True},
        "incomplete": {"execution_complete": False},
        "wrong-before": {"before": _binding(product="other")},
        "replayed-result": {"replay_green_injected": True},
    }[mismatch]
    sequence = fields.pop("sequence", 3)
    runtime.test_receipts.append(_check(sequence, stable=True, **fields))
    projection = runtime._catalog_sync()
    binding_unknowns = [row for row in projection.blocking_unknowns() if row.predicate == "check.binding"]
    assert len(binding_unknowns) == 1
    assert binding_unknowns[0].receipt_refs == ("check-completion:2",)


def test_an_older_green_receipt_cannot_resolve_newer_binding_debt(runtime):
    projection = runtime._catalog_sync()
    assert len(projection.blocking_unknowns()) == 1

    runtime.test_receipts.append(_check(
        1, stable=True, exit_code=0, outcome="PASS",
    ))
    assert len(runtime._catalog_sync().blocking_unknowns()) == 1


def test_a_resolved_binding_can_become_unstable_again(runtime):
    runtime.test_receipts.append(_check(3, stable=True))
    assert runtime.catalog_completion_blocker() is None
    runtime.test_receipts.append(_check(4, stable=False, before=_binding(product="other")))
    assert runtime.catalog_completion_blocker()["detail"].endswith("check.binding: unstable_binding")
    runtime.test_receipts.append(_check(5, stable=True))
    assert runtime.catalog_completion_blocker() is None


def test_an_unadmitted_owner_receipt_cannot_resolve_native_binding(runtime):
    (unknown,) = runtime._catalog_sync().blocking_unknowns()
    runtime.owner._receipts.append({
        "kind": "check",
        "receipt_id": "unadmitted",
        "admitted_seq": 8,
        "host_admitted": False,
        "resolves_unknown_ids": [unknown.unknown_id],
        "catalog_native_check_binding": True,
    })
    assert runtime._catalog_sync().blocking_unknowns() == (unknown,)


def test_a_recovered_binding_cannot_authorize_an_edit_of_changed_source(runtime):
    from stateframe.engine.probes.react_repair import str_replace_edit

    runtime.test_receipts.append(_check(3, stable=True))
    assert runtime.catalog_completion_blocker() is None

    root = runtime.owner.root
    source = root / "product.py"
    source.write_bytes(b"number = 1\n")
    model_reads = ModelReadRevisionLedger({"product.py": revision_of(source.read_bytes())})
    concurrent_source = b"number = 1\n# A subsequent change.\n"
    source.write_bytes(concurrent_source)

    result = str_replace_edit(
        source, "number = 1", "number = 2", root=root, model_read_revisions=model_reads,
    )
    assert result.startswith("str_replace REJECTED: product.py changed since your last read")
    assert source.read_bytes() == concurrent_source
