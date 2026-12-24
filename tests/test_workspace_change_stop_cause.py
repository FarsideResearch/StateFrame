"""A stop before a send names an outside file change as its cause, and only then."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from kernel_live_projection import WorkspaceViewStore
from kernel_request_reprepare import workspace_change_fields

CAUSE = {"stop_cause": "workspace_changed", "stop_files": ["server.log"]}


@pytest.fixture
def runtime(tmp_path):
    (tmp_path / "app.py").write_text("value = 1\n")
    store = WorkspaceViewStore(tmp_path, "env")
    store.current_view()
    return SimpleNamespace(_workspace_view_store=store, root=tmp_path)


def test_no_change_has_no_cause(runtime):
    runtime._workspace_view_store.current_view("external")
    assert workspace_change_fields(runtime) == {}
    assert workspace_change_fields(None) == {}
    assert workspace_change_fields(SimpleNamespace()) == {}


def test_an_outside_change_is_the_cause(runtime):
    (runtime.root / "server.log").write_text("line\n")
    runtime._workspace_view_store.current_view("external")
    assert workspace_change_fields(runtime) == CAUSE


@pytest.mark.parametrize("boundary", ["external", "test"])
def test_a_write_by_the_engine_or_a_test_is_not_the_cause(runtime, boundary):
    store = runtime._workspace_view_store
    (runtime.root / "app.py").write_text("value = 22\n")
    if boundary == "external":
        store.note_mutation(("app.py",))
    store.current_view(boundary)
    assert workspace_change_fields(runtime) == {}
