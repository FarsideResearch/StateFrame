"""The semantic site inventory must be a fixed point of plan -> attach -> validate.

Regression for FrameAllocationReplanNeeded("allocation semantic site inventory
changed") voids (fl-paa3-webhook step 45, fl-g9s3-webhook): the latest read was a
protected test, so the planned frame had no open site. attach_typed_state then
dropped the context's open-site anchor, and validation's second _next_sites fell
through to the ledger's older editable read and found a site the plan never had.
The floor replan rebuilt from the same attached context and failed the same way.
"""

from types import SimpleNamespace

import pytest

import kernel_remaining_sites
from kernel_frame_optional_allocation import site_identity
from kernel_stateframe_framefit5 import _next_sites, attach_typed_state


def _workspace(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pkg/worker.py").write_text('"""Worker."""\nVALUE = 1\n')
    (tmp_path / "tests/test_delivery.py").write_text("def test_x():\n    assert True\n")
    runtime = SimpleNamespace(
        owner=SimpleNamespace(root=tmp_path),
        protected_tests={(tmp_path / "tests/test_delivery.py").resolve()},
    )
    # Minimized from the recorded journal: an earlier editable read in the
    # ledger, then the latest site action is a read of a protected test.
    context = {
        "ledger": {"rows": [
            {"kind": "read", "path": "pkg/worker.py", "lines": {"start": 1, "end": 2}},
        ]},
        "open_edit_site": {"path": "tests/test_delivery.py",
                           "lines": {"start": 1, "end": 2, "total": 2}},
    }
    return runtime, context


@pytest.fixture(autouse=True)
def _no_ticket_inventory(monkeypatch):
    monkeypatch.setattr(kernel_remaining_sites, "remaining_site_inventory", lambda _r: [])


def _ids(runtime, context):
    return [site_identity(site) for site in _next_sites(runtime, context)]


def test_attached_context_reproduces_planned_empty_inventory(tmp_path):
    runtime, context = _workspace(tmp_path)
    planned = _next_sites(runtime, context)
    assert planned == []
    attached = attach_typed_state(context, {"next_site": None, "open_sites": planned})
    # validate_allocation_authority compares exactly these identities.
    assert _ids(runtime, attached) == [site_identity(site) for site in planned]


def test_floor_replan_from_attached_context_converges(tmp_path):
    runtime, context = _workspace(tmp_path)
    planned = _next_sites(runtime, context)
    attached = attach_typed_state(context, {"next_site": None, "open_sites": planned})
    # The floor replan plans again from runtime._framefit_action_context (the
    # attached context), re-attaches, then validates: every round must agree.
    current = attached
    for _round in range(3):
        replanned = _next_sites(runtime, current)
        current = attach_typed_state(
            current, {"next_site": replanned[0] if replanned else None,
                      "open_sites": replanned})
        assert [site_identity(s) for s in replanned] == _ids(runtime, current)
        assert replanned == planned


def test_editable_anchor_still_round_trips(tmp_path):
    runtime, context = _workspace(tmp_path)
    context["open_edit_site"] = {"path": "pkg/worker.py", "lines": {"start": 2, "end": 2}}
    planned = _next_sites(runtime, context)
    assert [site["path"] for site in planned] == ["pkg/worker.py"]
    attached = attach_typed_state(context, {"next_site": planned[0], "open_sites": planned})
    assert _ids(runtime, attached) == [site_identity(site) for site in planned]
