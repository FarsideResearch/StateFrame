"""Exact final edit of a created test. No extra product or original authority."""

import copy
import json
from types import SimpleNamespace

import pytest
from kernel_continuation_state import ContinuationError
from kernel_native_created_check import (
    attest,
    forget_stale_ownership,
    record_file_effect,
    verify_final,
)
from kernel_native_effect_chain import revision

FILE = "tests/test_module.py"
SOURCE = "def test_case():\n    assert 1 == 1\n"
REF = revision(SOURCE)
FIRST = {"path": "app.py", "old_str": "x", "new_str": "y"}
LAST = {"path": FILE, "old_str": "1 == 1", "new_str": "2 == 2"}
NAMES = ["str_replace", "str_replace"]


@pytest.fixture()
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_NATIVE_PREFIX_AUTHORITY", "1")
    path = tmp_path / FILE
    path.parent.mkdir()
    path.write_text(SOURCE)
    row = {"tier": "USER-REPO", "files": {"app.py": {}}}
    rt = SimpleNamespace(
        owner=SimpleNamespace(root=tmp_path, task_row=row),
        protected_tests={},
        _row_role_parent_binding={"product_files": {"app.py": "initial"}, "harness_files": {}},
        _row_role_parent_tests=frozenset(),
    )
    calls = [
        {"function": {"name": "str_replace", "arguments": json.dumps(args)}}
        for args in [FIRST, LAST]
    ]
    origin = {"product_files": {"app.py": "original"}, "harness_files": {FILE: REF}}
    ownership = {}
    record_file_effect(rt, ownership, file_action("file_create"), {
        "result": "APPLIED", "before_binding": rt._row_role_parent_binding, "after_binding": origin,
    })
    return rt, ownership, {str(path)}, calls, origin


def file_action(name):
    return {"function": {"name": name, "arguments": json.dumps({"path": FILE})}}


@pytest.mark.parametrize("origin", ["file_move", "shell", "parallel", "str_replace", "refused",
                                    "preexisting", "ghost"])
def test_no_ownership_without_successful_native_creation(case, origin):
    rt, ownership, created, calls, binding = case
    ownership.clear()
    before = copy.deepcopy(rt._row_role_parent_binding)
    args = file_action(origin if origin not in {"refused", "preexisting", "ghost"} else "file_create")
    if origin == "preexisting":
        before["harness_files"][FILE] = REF
    elif origin == "ghost":
        (rt.owner.root / FILE).rename(rt.owner.root / "moved.py")
    record_file_effect(rt, ownership, args, {
        "result": "REFUSED" if origin == "refused" else "APPLIED",
        "before_binding": before, "after_binding": binding,
    })
    assert not attest(rt, ownership, created, calls, binding)


def test_different_file_with_same_bytes_loses_ownership(case):
    rt, ownership, _, calls, _ = case
    path = rt.owner.root / FILE
    path.rename(path.with_name("other.py"))
    path.write_text(SOURCE)
    assert forget_stale_ownership(rt, ownership, calls[1]) == FILE
    assert not ownership


def test_native_exact_edit_advances_ownership(case):
    rt, ownership, created, calls, binding = case
    assert forget_stale_ownership(rt, ownership, calls[1]) is None
    source = SOURCE.replace("1 == 1", "2 == 2")
    (rt.owner.root / FILE).write_text(source)
    updated = {**binding, "harness_files": {FILE: revision(source)}}
    record_file_effect(rt, ownership, calls[1], {
        "result": "APPLIED", "before_binding": binding, "after_binding": updated,
    })
    assert attest(rt, ownership, created, calls, updated) == {
        "created_check": {"path": FILE, "revision": revision(source)}
    }


def test_host_binds_one_source(case):
    assert attest(*case) == {"created_check": {"path": FILE, "revision": REF}}


@pytest.mark.parametrize("why", [
    "outside", "original_test", "original_product", "current_product", "unit",
    "task_scope", "not_created", "unsupported", "generic", "protected", "unknown",
    "two_tests", "link", "prior_source_absent", "disabled", "wrong_order", "bad_args",
    "noncanonical", "config", "more_calls", "discovery", "off", "changed_source",
    "same_bytes_new_inode", "known_original", "symlink_parent",
])
def test_no_proof(case, why, monkeypatch):
    rt, _, created, calls, origin = case
    row = rt.owner.task_row
    path = rt.owner.root / FILE
    if why == "outside":
        row["tier"] = "other"
    elif why == "original_test":
        rt._row_role_parent_binding["harness_files"][FILE] = REF
    elif why == "original_product":
        rt._row_role_parent_binding["product_files"][FILE] = REF
    elif why == "current_product":
        origin["product_files"][FILE] = REF
    elif why == "unit":
        rt._unit_policy = object()
    elif why == "task_scope":
        row["task_file_scope"] = ["app.py"]
    elif why == "not_created":
        created.clear()
    elif why == "unsupported":
        calls[-1]["function"]["name"] = "edit"
    elif why == "generic":
        row["runner_kind"] = "generic"
    elif why == "protected":
        rt.protected_tests[path] = "protected"
    elif why == "unknown":
        del rt._row_role_parent_binding
    elif why == "two_tests":
        row["public_tests"] = {FILE: SOURCE}
    elif why == "link":
        (path.parent / "another").hardlink_to(path)
    elif why == "prior_source_absent":
        origin["harness_files"] = {}
    elif why == "disabled":
        # A non-native action cannot create the solver-owned entry.
        case[1].clear()
    elif why == "wrong_order":
        calls.reverse()
    elif why == "bad_args":
        calls[-1]["function"]["arguments"] = "[]"
    elif why == "noncanonical":
        calls[-1]["function"]["arguments"] = json.dumps({"path": "tests/../" + FILE})
    elif why == "config":
        calls[-1]["function"]["arguments"] = json.dumps({"path": "tests/conftest.py"})
    elif why == "more_calls":
        calls.append(calls[-1])
    elif why == "discovery":
        row["scope_source"] = "discovery"
    elif why == "off":
        row["protect_tests"] = "off"
    elif why == "changed_source":
        path.write_text(SOURCE + "# changed")
    elif why == "same_bytes_new_inode":
        path.rename(path.with_name("saved.py"))
        path.write_text(SOURCE)
    elif why == "known_original":
        rt._row_role_parent_tests = frozenset({FILE})
    elif why == "symlink_parent":
        actual = path.parent.rename(path.parent.with_name("actual"))
        path.parent.symlink_to(actual, target_is_directory=True)
    assert not attest(*case)


@pytest.mark.parametrize("mode", [
    "valid", "legacy", "stale", "partial", "no_delivery", "other_path", "changed",
    "not_terminal", "ambiguous", "wrong_kind", "same_product", "empty",
])
def test_final_requires_delivered_source_and_prior_product_effect(case, mode):
    _, _, _, calls, origin = case
    batch = {"calls": calls, "origin_binding": origin, **attest(*case)}
    current = copy.deepcopy(origin)
    current["product_files"]["app.py"] = "new"
    args = [dict(FIRST), dict(LAST)]
    names = list(NAMES)
    text = SOURCE
    if mode == "legacy":
        del batch["created_check"]
    elif mode == "stale":
        batch["created_check"]["revision"] = revision(SOURCE + "# stale")
    elif mode == "partial":
        text = SOURCE[:-2]
    elif mode == "other_path":
        args[1]["path"] = "tests/test_alt.py"
    elif mode == "changed":
        current["harness_files"][FILE] = revision(SOURCE + "# new")
    elif mode == "not_terminal":
        batch["calls"].append(calls[0])
    elif mode == "ambiguous":
        args[1]["old_str"] = "1"
    elif mode == "empty":
        args[1]["old_str"] = ""
    elif mode == "wrong_kind":
        names[-1] = "edit"
    elif mode == "same_product":
        current = origin
    payload = {"messages": [{"role": "user", "content": f"[Working source: {FILE}]\n{text}"}]}

    def verify():
        return verify_final(batch, payload, current, 1, names, args,
                            final_delivery=mode != "no_delivery")

    if mode in {"valid", "legacy"}:
        assert verify() is (mode == "valid")
    else:
        with pytest.raises(ContinuationError):
            verify()


@pytest.mark.parametrize("mode", ["eligible", "refused", "unbound", "original", "disabled"])
def test_creation_hint_only_follows_a_bound_native_creation(case, mode, monkeypatch):
    from kernel_native_tools import CREATED_CHECK_HINT, NativeToolBatch
    from kernel_pilot import ACTIVE_RUNTIME

    rt, _, _, _, binding = case
    if mode == "original":
        rt._row_role_parent_tests = frozenset({FILE})
    elif mode == "disabled":
        monkeypatch.setenv("KERNEL_NATIVE_PREFIX_AUTHORITY", "0")
        monkeypatch.setenv("KERNEL_FRAME_EDIT_INTEGRITY", "1")
    result = "REFUSED" if mode == "refused" else "APPLIED"
    batch = NativeToolBatch()
    batch.index = 1
    batch.inflight = {"id": "native_origin_0", **file_action("file_create")}
    batch.journal = SimpleNamespace(emit=lambda *args, **kwargs: {})
    token = ACTIVE_RUNTIME.set(rt)
    try:
        batch.action_closed({
            "result": result,
            "step_record_id": "closed",
            "before_binding": rt._row_role_parent_binding,
            "after_binding": {} if mode == "unbound" else binding,
        })
        message = batch.model_receipt_message()
    finally:
        ACTIVE_RUNTIME.reset(token)
    content = message["content"] if message else ""
    if mode == "eligible":
        assert f"file_create {FILE}: APPLIED" in content
        assert CREATED_CHECK_HINT in content
    else:
        assert CREATED_CHECK_HINT not in content
