"""Thread-safe in-memory profile storage with atomic batch support."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from threading import RLock
from typing import Iterator

from .types import MigrationPhase, MigrationStatus, ProfileNotFound, validate_profile_id


class InjectedCrash(RuntimeError):
    """A deterministic failure raised at a configured transaction boundary."""


class MemoryProfileStore:
    """Store profile rows, schema version, and migration checkpoint together."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._rows: dict[int, dict[str, object]] = {}
        self._schema_version = 1
        self._migration: MigrationStatus | None = None
        self._failure: tuple[str, int] | None = None
        self._commit_number = 0

    def inject_crash(self, boundary: str, commit_number: int = 1) -> None:
        """Raise once before or after a selected future transaction commit."""
        if boundary not in {"before_commit", "after_commit"}:
            raise ValueError("boundary must be before_commit or after_commit")
        if isinstance(commit_number, bool) or not isinstance(commit_number, int) or commit_number < 1:
            raise ValueError("commit_number must be a positive integer")
        with self._lock:
            self._failure = (boundary, commit_number)
            self._commit_number = 0

    def clear_crash(self) -> None:
        """Remove an armed failure without changing persisted data."""
        with self._lock:
            self._failure = None
            self._commit_number = 0

    @contextmanager
    def transaction(self) -> Iterator[MemoryProfileStore]:
        """Serialize a mutation batch and roll it back on ordinary exceptions."""
        with self._lock:
            before = (
                deepcopy(self._rows),
                self._schema_version,
                deepcopy(self._migration),
            )
            try:
                yield self
                boundary = self._advance_commit()
                if boundary == "before_commit":
                    self._restore(before)
                    raise InjectedCrash("injected crash before commit")
                if boundary == "after_commit":
                    raise InjectedCrash("injected crash after commit")
            except InjectedCrash:
                raise
            except BaseException:
                self._restore(before)
                raise

    def _advance_commit(self) -> str | None:
        if self._failure is None:
            return None
        boundary, target = self._failure
        self._commit_number += 1
        if self._commit_number != target:
            return None
        self._failure = None
        return boundary

    def _restore(self, snapshot: tuple[dict[int, dict[str, object]], int, MigrationStatus | None]) -> None:
        self._rows, self._schema_version, self._migration = snapshot

    def insert(self, profile_id: int, row: dict[str, object]) -> None:
        """Insert one row without replacing an existing identifier."""
        profile_id = validate_profile_id(profile_id)
        with self._lock:
            if profile_id in self._rows:
                raise ValueError(f"profile already exists: {profile_id}")
            self._rows[profile_id] = deepcopy(row)

    def get(self, profile_id: int) -> dict[str, object] | None:
        """Return a detached row or None."""
        profile_id = validate_profile_id(profile_id)
        with self._lock:
            row = self._rows.get(profile_id)
            return deepcopy(row) if row is not None else None

    def require(self, profile_id: int) -> dict[str, object]:
        """Return a detached row or raise a typed error."""
        row = self.get(profile_id)
        if row is None:
            raise ProfileNotFound(profile_id)
        return row

    def put(self, profile_id: int, row: dict[str, object]) -> None:
        """Replace one existing row."""
        profile_id = validate_profile_id(profile_id)
        with self._lock:
            if profile_id not in self._rows:
                raise ProfileNotFound(profile_id)
            self._rows[profile_id] = deepcopy(row)

    def delete(self, profile_id: int) -> bool:
        """Delete a row and report whether it was present."""
        profile_id = validate_profile_id(profile_id)
        with self._lock:
            return self._rows.pop(profile_id, None) is not None

    def list_ids(self, after_id: int = 0, through_id: int | None = None, limit: int | None = None) -> list[int]:
        """Return ascending identifiers within a bounded key range."""
        if isinstance(after_id, bool) or not isinstance(after_id, int) or after_id < 0:
            raise ValueError("after_id must be a nonnegative integer")
        if through_id is not None:
            if isinstance(through_id, bool) or not isinstance(through_id, int) or through_id < 0:
                raise ValueError("through_id must be a nonnegative integer")
            if through_id < after_id:
                return []
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("limit must be a positive integer")
        with self._lock:
            result = sorted(
                key for key in self._rows if key > after_id and (through_id is None or key <= through_id)
            )
            return result if limit is None else result[:limit]

    @property
    def schema_version(self) -> int:
        with self._lock:
            return self._schema_version

    @schema_version.setter
    def schema_version(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (1, 2):
            raise ValueError("schema_version must be 1 or 2")
        with self._lock:
            self._schema_version = value

    @property
    def migration(self) -> MigrationStatus:
        with self._lock:
            if self._migration is None:
                return MigrationStatus(MigrationPhase.LEGACY, 0, 0)
            return deepcopy(self._migration)

    @migration.setter
    def migration(self, value: MigrationStatus) -> None:
        if not isinstance(value, MigrationStatus):
            raise TypeError("migration must be a MigrationStatus")
        with self._lock:
            self._migration = deepcopy(value)

    def clear_migration(self) -> None:
        """Clear migration progress and return the phase to the legacy default."""
        with self._lock:
            self._migration = None

    def snapshot(self) -> dict[int, dict[str, object]]:
        """Return all rows as detached values for diagnostics and tests."""
        with self._lock:
            return deepcopy(self._rows)

    def count(self) -> int:
        with self._lock:
            return len(self._rows)
