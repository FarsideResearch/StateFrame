"""Exercise CONVERGE collisions at the solver request boundary."""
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
def test_converge_settles_pending_notice_on_the_same_solver_request(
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
    matching = [raw for raw in bodies if CONVERGENCE.encode() in raw]
    assert len(matching) == 1, detail
    (wire,) = matching
    assert json.loads(wire)["tools"]
    assert all(not any(notice.encode() in raw for notice in (CONVERGENCE, PREFLIGHT, STALL))
               for raw in sides)
    (request_id,) = [row["request_id"] for row in events if _kind(row) == "request_body"
                     and row["payload_sha256"] == "sha256:" + sha256(wire).hexdigest()]
    superseded = [row for row in events if _kind(row) == "v46_mechanism_notice_superseded"]
    if pending == "premortem":
        assert PREFLIGHT.encode() in wire, "CONVERGE displaced the pending premortem"
        assert sum(raw.count(PREFLIGHT.encode()) for raw in bodies) == 1
        assert not superseded
        (_v46_receipt,) = [row for row in events if _kind(row) == "v46_mechanism_notice_delivered"
                           and row["notice"] == PREFLIGHT and row["request_id"] == request_id]
        assert _v46_receipt["content_bytes"] == len(PREFLIGHT.encode())
    else:
        assert all(STALL.encode() not in raw for raw in bodies)
        assert len(superseded) == 1, "the superseded STALLWIRE notice needs a receipt"
        (receipt,) = superseded
        assert (receipt["request_id"], receipt["reason"], receipt["notice"]) == (
            request_id, "convergence", STALL,
        )
    (receipt,) = [row for row in events if _kind(row) == "convergence_notice_delivered"]
    assert (receipt["request_id"], receipt["notice"], receipt["content_bytes"]) == (
        request_id, CONVERGENCE, len(CONVERGENCE.encode()),
    )
    assert not [row for row in events if _kind(row) == "content_delivery_missed"
                and row.get("content") in {"convergence_notice", "v46_mechanism_notice"}]
