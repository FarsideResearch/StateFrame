"""A repair turn can still need a new file after existing tests turn green."""
from __future__ import annotations

from types import SimpleNamespace

import kernel_capability_floor as floor
import kernel_unit_policy
import pytest


def _schema(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


def _names(result) -> list[str]:
    return [r["function"]["name"] for r in result]


def test_file_operations_keep_current_authorized_schemas(monkeypatch):
    monkeypatch.setenv(floor.MODE_ENV, "on")
    read, create, move, delete = map(_schema, ("read", "file_create", "file_move", "file_delete"))
    response = floor.apply_floor([read], [move, create, delete], admissible=lambda name: True)
    assert response == [read, delete, move, create]
    assert response[-1]["function"] is not create["function"]


def test_does_not_duplicate_or_replace_selected_creation(monkeypatch):
    monkeypatch.setenv(floor.MODE_ENV, "on")
    create = _schema("file_create")
    create["function"]["description"] = "request-specific schema"
    selected = [create, _schema("read")]
    assert floor.apply_floor(selected, [_schema("file_create")]) == selected


@pytest.mark.parametrize("blocked", ["absent", "unit", "denied", "unknown", "off", "inactive"])
def test_creation_stays_out_unless_available_and_permitted(monkeypatch, blocked):
    monkeypatch.setenv(floor.MODE_ENV, "off" if blocked == "off" else "on")
    if blocked == "unit":
        policy = SimpleNamespace(allowed_tools=frozenset({"read", "file_move"}))
        monkeypatch.setattr(kernel_unit_policy, "active", lambda: policy)

    def admit(name):
        if blocked == "unknown":
            raise RuntimeError("admission unavailable")
        return blocked != "denied" or name != "file_create"

    available = [] if blocked == "absent" else [_schema("file_create")]
    result = floor.apply_floor([_schema("read")], available, admissible=admit, active=blocked != "inactive")
    assert _names(result) == ["read"]
