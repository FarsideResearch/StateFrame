"""Append-only in-memory activity log."""

from __future__ import annotations

from types import MappingProxyType
from threading import RLock
from typing import Mapping

from vaultdocs.clock import Clock, SystemClock
from vaultdocs.errors import ValidationError
from vaultdocs.models import AuditEntry


class AuditLog:
    """Thread-safe audit log with monotonically increasing sequence numbers."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._lock = RLock()
        self._entries: list[AuditEntry] = []

    def append(
        self,
        *,
        event_kind: str,
        workspace_id: str,
        actor_id: str,
        resource_id: str | None,
        action: str,
        outcome: str,
        details: Mapping[str, str | int | bool | tuple[str, ...]] | None = None,
    ) -> AuditEntry:
        values = dict(details or {})
        required = (event_kind, workspace_id, actor_id, action, outcome)
        if any(not isinstance(value, str) or not value.strip() for value in required):
            raise ValidationError("event, workspace, actor, action, and outcome are required")
        if resource_id is not None and (not isinstance(resource_id, str) or not resource_id.strip()):
            raise ValidationError("resource_id must be absent or a non-empty string")
        if any(not isinstance(key, str) or not key.strip() for key in values):
            raise ValidationError("audit detail keys must not be empty")
        if any(
            not isinstance(value, (str, int, bool, tuple))
            or isinstance(value, tuple)
            and any(not isinstance(item, str) for item in value)
            for value in values.values()
        ):
            raise ValidationError("audit details must contain scalar values or string tuples")
        with self._lock:
            entry = AuditEntry(
                sequence=len(self._entries) + 1,
                occurred_at_ms=self._clock.now_ms(),
                event_kind=event_kind,
                workspace_id=workspace_id,
                actor_id=actor_id,
                resource_id=resource_id,
                action=action,
                outcome=outcome,
                details=MappingProxyType(values),
            )
            self._entries.append(entry)
            return entry

    def entries(
        self,
        *,
        workspace_id: str | None = None,
        resource_id: str | None = None,
        event_kind: str | None = None,
    ) -> tuple[AuditEntry, ...]:
        with self._lock:
            return tuple(
                entry
                for entry in self._entries
                if (workspace_id is None or entry.workspace_id == workspace_id)
                and (resource_id is None or entry.resource_id == resource_id)
                and (event_kind is None or entry.event_kind == event_kind)
            )

    def last_sequence(self) -> int:
        with self._lock:
            return len(self._entries)

    def __len__(self) -> int:
        return self.last_sequence()
