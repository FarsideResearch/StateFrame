"""The displayed edit list can grow only after host admission. Scope remains immutable."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from types import SimpleNamespace

import pytest
from detreason.world_knowledge import WorldKnowledgeStore
from kernel_context_scope import ContextScopeError, bind_runtime
from kernel_edit_affordance import apply_frame, contract, frame_edit_contract
from kernel_host_facts import permission_projection
from kernel_read_reuse_visibility import editable_read_paths
from kernel_retained_context import RetainedContext


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_EDIT_AFFORDANCE", "1")
    monkeypatch.setenv("STATEFRAME_VIEW", "operational")
    monkeypatch.setenv("STATEFRAME_CONTEXT_SCOPE_ISOLATION", "1")
    owner = SimpleNamespace(
        root=tmp_path,
        task_row={"allowed_product_paths": ["app"]},
        world=WorldKnowledgeStore("fixture"),
    )
    grant = contract(
        multi_file=True, entry_path=None, entry_fn=None, product_paths=["app/main.py"]
    )
    journal = SimpleNamespace(
        run_id="fixture",
        emit=lambda *args, **kwargs: None,
        manifest={"edit_affordance": deepcopy(grant["edit_authority"])},
    )
    run = SimpleNamespace(owner=owner, journal=journal, edit_contract=grant)
    bind_runtime(run)
    return run


def test_only_host_admissions_reach_the_display_and_read_priority(runtime):
    grant = deepcopy(runtime.edit_contract)
    runtime.owner.task_row["_edit_scope_widened"] = ["app/extra.py"]
    assert frame_edit_contract(runtime) is runtime.edit_contract
    assert editable_read_paths(runtime) == {"app/main.py"}
    runtime._frame_widened_paths = ("app/second.py", "app/third.py", "app/second.py")
    view = frame_edit_contract(runtime)
    frame = {}
    apply_frame(frame, view, "app/main.py", authority=True)
    shown = frame["action_prerequisites"]["edit_scope"]
    assert shown == permission_projection(edit_contract=view)["edit_authority"]
    assert shown["editable_paths"] == ["app/main.py", "app/second.py", "app/third.py"]
    assert editable_read_paths(runtime) == set(shown["editable_paths"])
    assert runtime.edit_contract == grant
    assert runtime.journal.manifest["edit_affordance"] == grant["edit_authority"]
    assert bind_runtime(runtime) is runtime.context_scope


def test_widened_display_does_not_authorize_a_changed_grant(runtime):
    scope = runtime.context_scope
    retained = RetainedContext(runtime.owner, runtime.journal, scope=scope)
    runtime._frame_widened_paths = ("app/second.py",)
    assert scope.authorize_dispatch("read") is None
    runtime.edit_contract["edit_authority"]["editable_paths"].append("app/second.py")
    assert scope.authorize_dispatch("read") is not None
    with pytest.raises(ContextScopeError):
        retained.invalidate_changes({}, {}, "edit")


def test_refresh_keeps_historical_and_current_evidence(runtime):
    scope = runtime.context_scope
    retained = RetainedContext(runtime.owner, runtime.journal, scope=scope)
    relative = "app/second.py"
    path = runtime.owner.root / relative
    path.parent.mkdir()
    old = b"VALUE = 10\n"
    new = b"VALUE = 20\n"
    path.write_bytes(old)
    old_ref = retained.observe_source(relative, old, "read")
    runtime._frame_widened_paths = (relative,)
    assert relative in frame_edit_contract(runtime)["edit_authority"]["editable_paths"]
    path.write_bytes(new)
    before = {"product_files": {relative: _digest(old)}}
    after = {"product_files": {relative: _digest(new)}}
    changed = retained.invalidate_changes(before, after, "edit")
    assert changed == [relative]
    retained.refresh_changes(changed, after, "edit")
    scope.assert_archive(retained.archive)
    historic = retained.archive.recall(old_ref, after["product_files"])
    current = retained.archive.recall(
        historic["current_reference"], after["product_files"]
    )
    assert historic["freshness"] == "historical" and historic["content"] == old.decode()
    assert current["freshness"] == "current" and current["content"] == new.decode()


@pytest.mark.parametrize(
    "value",
    [
        None,
        {"edit_authority": {"editable_all": True, "editable_paths": []}},
        {"edit_authority": {"editable_paths": None}},
        {"edit_authority": None},
    ],
)
def test_no_list_materialized_for_unlisted_or_compact_contracts(value):
    run = SimpleNamespace(edit_contract=value, _frame_widened_paths=("app/other.py",))
    assert frame_edit_contract(run) is value
