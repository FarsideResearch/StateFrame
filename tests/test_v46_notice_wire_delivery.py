"""Prove that active mechanism notices settle on their solver requests."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
from test_jit_wire_delivery_e2e import _drive, _kind
from test_jit_wire_delivery_e2e import pytestmark as linux_only

pytestmark = linux_only


@pytest.mark.host_sandbox
@pytest.mark.parametrize("mode", ["delivered", "missed", "off"])
def test_v46_notices_get_receipts_for_the_solver_wire(tmp_path: Path, mode: str) -> None:
    name = "v46_mechanism_notice"
    prefixes = ("[contract] ASK_ONE: goal=", "[preflight] premortem=0 risks")
    switch = "off" if mode == "off" else "on"
    bodies, sides, events, detail = _drive(
        tmp_path,
        task="Adjust the calculation in pkg/core.py.",
        patched="kernel_wire_delivery.py",
        patch="def append_carried(*args, **kwargs):\n    return False\n" if mode == "missed" else "",
        switches={
            "STATEFRAME_DETREASON_FRONT_DOOR": switch,
            "STATEFRAME_DETREASON_PREMORTEM": switch,
            "STATEFRAME_DETREASON_SUFFICIENCY": "off",
            "STATEFRAME_DETREASON_DIAGNOSIS": "off",
            "STATEFRAME_DETREASON_WORLD_MODEL": "off",
            "STATEFRAME_DETREASON_SKEPTIC": "off",
        },
    )
    request_ids = {event["payload_sha256"]: event["request_id"]
                   for event in events if _kind(event) == "request_body"}
    solver = [raw for raw in bodies if json.loads(raw).get("tools")]
    assert solver, detail
    solver_ids = {request_ids["sha256:" + sha256(raw).hexdigest()] for raw in solver}
    for raw in sides:
        assert all(prefix.encode() not in raw for prefix in prefixes)
    delivered = [event for event in events if _kind(event) == f"{name}_delivered"]
    missed = [event for event in events
              if _kind(event) == "content_delivery_missed" and event.get("content") == name]
    rendered = [event for event in events if _kind(event) == f"{name}_rendered"]
    if mode == "off":
        assert [event["notice"] for event in rendered] == ["[preflight] risk=unknown"]
        assert all(prefix.encode() not in raw for prefix in prefixes for raw in bodies)
        assert not delivered and not missed
        return
    assert len(rendered) == 2, (rendered, detail)
    # The task is already on the wire once; the contract notice must not restate it.
    assert all("Adjust the calculation in pkg/core.py." not in event["notice"] for event in rendered)
    assert all(any(event["notice"].startswith(prefix) for event in rendered) for prefix in prefixes)

    if mode == "missed":
        assert all(prefix.encode() not in raw for prefix in prefixes for raw in bodies)
        assert not delivered, delivered
        rendered_notices = {(event["request_id"], event["notice"]) for event in rendered}
        missed_notices = {(event["request_id"], event["notice"]) for event in missed}
        assert len(missed) == len(rendered)
        assert rendered_notices == missed_notices
        assert {event["request_id"] for event in missed} <= solver_ids
        return

    absent = [prefix for prefix in prefixes if not any(prefix.encode() in raw for raw in solver)]
    assert not absent, f"rendered notices missing from solver requests: {absent}"
    assert not missed, missed
    assert len(delivered) == len(rendered)
    for event in rendered:
        notice = event["notice"]
        marker = json.dumps(notice)[1:-1].encode()
        assert sum(raw.count(marker) for raw in bodies) == 1, notice
        (wire,) = [raw for raw in solver if marker in raw]
        request_id = request_ids["sha256:" + sha256(wire).hexdigest()]
        assert request_id == event["request_id"]
        (receipt,) = [row for row in delivered if row["request_id"] == request_id]
        assert receipt["notice"] == notice
        assert receipt["content_bytes"] == len(notice.encode("utf-8"))
