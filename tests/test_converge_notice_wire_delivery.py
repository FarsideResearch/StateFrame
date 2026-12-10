"""Check pending notice delivery when a legacy producer sets the removed CONVERGE field."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
from test_jit_wire_delivery_e2e import _drive, _kind
from test_jit_wire_delivery_e2e import pytestmark as linux_only

pytestmark = linux_only

CONVERGENCE = "[CONVERGE] unchanged evidence repeat=2: fixture"
PREFLIGHT = "[preflight] premortem=0 risks"
STALL = "[STALLWIRE] last failing assertion/output: fixture"


@pytest.mark.host_sandbox
@pytest.mark.parametrize("pending", ["premortem", "stallwire"])
def test_stale_converge_state_preserves_the_pending_solver_notice(
    tmp_path: Path, pending: str,
) -> None:
    bodies, sides, events, detail = _drive(
        tmp_path,
        task="Adjust the calculation in pkg/core.py.",
        patched="kernel_v46_mechanism_wiring.py",
        patch=f"""
_original_before_action = before_action
def before_action(runtime, kind, arguments):
    _original_before_action(runtime, kind, arguments)
    if getattr(runtime, '_v46_mechanism_notice', None) == {PREFLIGHT!r}:
        runtime._convergence_notice = {CONVERGENCE!r}
        _emit(runtime, "fixture_legacy_notice_set", {{"pending": {pending!r}}})
        if {pending!r} == 'stallwire':
            runtime._v46_mechanism_notice = {STALL!r}
""",
        switches={
            "STATEFRAME_DETREASON_FRONT_DOOR": "on",
            "STATEFRAME_DETREASON_PREMORTEM": "on",
            "STATEFRAME_DETREASON_SUFFICIENCY": "off",
            "STATEFRAME_DETREASON_DIAGNOSIS": "off",
            "STATEFRAME_DETREASON_WORLD_MODEL": "off",
            "STATEFRAME_DETREASON_SKEPTIC": "off",
        },
    )
    attempts = [row for row in events if _kind(row) == "fixture_legacy_notice_set"]
    assert [row["payload"]["pending"] for row in attempts] == [pending], detail
    notice = PREFLIGHT if pending == "premortem" else STALL
    assert all(CONVERGENCE.encode() not in raw for raw in bodies)
    assert all(not any(marker.encode() in raw for marker in (CONVERGENCE, PREFLIGHT, STALL))
               for raw in sides)
    assert sum(raw.count(notice.encode()) for raw in bodies) == 1, detail
    wire, = [raw for raw in bodies if notice.encode() in raw]
    assert json.loads(wire)["tools"]
    request_id, = [row["request_id"] for row in events if _kind(row) == "request_body"
                   and row["payload_sha256"] == "sha256:" + sha256(wire).hexdigest()]
    receipt, = [row for row in events if _kind(row) == "v46_mechanism_notice_delivered"
                and row["notice"] == notice]
    assert (receipt["request_id"], receipt["content_bytes"]) == (request_id, len(notice.encode()))
    assert not [row for row in events if _kind(row) in {
        "v46_mechanism_notice_superseded", "convergence_notice_delivered",
    }]
    assert not [row for row in events if _kind(row) == "content_delivery_missed"
                and row.get("content") in {"convergence_notice", "v46_mechanism_notice"}]
