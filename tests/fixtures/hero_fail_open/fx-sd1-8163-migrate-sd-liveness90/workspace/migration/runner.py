"""Existing offline migration runner and online migration lifecycle."""

from __future__ import annotations

import logging
from typing import Iterator

from .codec import decode_display_name, decode_row, encode_display_name, normalize_display_name
from .schema import SchemaCatalog
from .store import MemoryProfileStore
from .types import (
    BackfillProgress,
    MigrationError,
    MigrationPhase,
    MigrationStatus,
    Profile,
    SchemaMismatch,
    validate_name,
    validate_profile_id,
)

logger = logging.getLogger(__name__)


class OfflineMigration:
    """Convert every legacy row in one all-or-nothing operation."""

    def __init__(self, store: MemoryProfileStore, catalog: SchemaCatalog | None = None) -> None:
        self.store = store
        self.catalog = catalog or SchemaCatalog(store)

    def run(self) -> int:
        """Move version 1 rows to version 2 and return the converted count."""
        if self.catalog.version == 2:
            return 0
        if self.store.migration.phase == MigrationPhase.BACKFILLING:
            raise MigrationError("offline migration cannot run during backfilling phase")
        if self.catalog.version != 1:
            raise ValueError("only schema version 1 can be migrated")
        converted = 0
        with self.store.transaction():
            original = self.store.snapshot()
            for profile_id, row in original.items():
                display_name = row.get("display_name")
                if not isinstance(display_name, str):
                    raise SchemaMismatch(f"profile {profile_id} has no legacy display_name")
                first_name, last_name = decode_display_name(display_name)
                self.store.put(
                    profile_id,
                    {"first_name": first_name, "last_name": last_name},
                )
                converted += 1
            self.catalog.set_version(2)
            self.store.migration = MigrationStatus(MigrationPhase.MODERN, 0, 0)
        return converted


class OnlineMigration:
    """Online migration from display_name to first_name/last_name."""

    def __init__(self, store: MemoryProfileStore, repository: ProfileRepository | None = None) -> None:
        self.store = store
        if repository is not None:
            if repository.store is not store:
                raise ValueError("repository must use the same store")
            self.repository = repository
        else:
            self.repository = ProfileRepository(store)

    def status(self) -> MigrationStatus:
        """Return the current store MigrationStatus."""
        return self.store.migration

    def start(self) -> MigrationStatus:
        """Start the online migration from the legacy phase."""
        phase = self.store.migration.phase
        if phase == MigrationPhase.MODERN:
            raise MigrationError("cannot start migration: already in modern phase")
        if phase != MigrationPhase.LEGACY:
            raise MigrationError(f"cannot start migration: current phase is {phase.value}")

        current_version = self.store.schema_version
        if current_version != 1:
            raise MigrationError(
                f"cannot start migration: expected schema version 1, got {current_version}"
            )

        # Find the highest profile id as high_water
        all_ids = self.store.list_ids()
        high_water = max(all_ids) if all_ids else 0

        self.store.migration = MigrationStatus(MigrationPhase.BACKFILLING, 0, high_water)
        return MigrationStatus(MigrationPhase.BACKFILLING, 0, high_water)

    def backfill(self, limit: int) -> BackfillProgress:
        """Examine and migrate at most `limit` profiles beyond the current cursor."""
        phase = self.store.migration.phase
        if phase != MigrationPhase.BACKFILLING:
            raise MigrationError(
                f"backfill requires backfilling phase, current phase is {phase.value}"
            )

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise MigrationError("limit must be a positive integer")

        current_status = self.store.migration
        cursor = current_status.cursor
        high_water = current_status.high_water

        # Get candidate ids: above cursor, at most high_water, in ascending order
        ids = self.store.list_ids(after_id=cursor, through_id=high_water, limit=limit)

        examined = 0
        migrated = 0

        for pid in ids:
            row = self.store.get(pid)
            if row is None:
                continue  # deleted row, skip
            examined += 1

            first = row.get("first_name")
            last = row.get("last_name")
            display = row.get("display_name")

            # Check if already has a valid complete normalized pair
            if isinstance(first, str) and isinstance(last, str):
                # Valid pair: first is one token, last is cleaned
                if self._is_valid_normalized(first, last):
                    # Already valid, don't overwrite
                    continue
                else:
                    # Invalid pair - SchemaMismatch, no row changed
                    raise SchemaMismatch(
                        f"profile {pid} has an invalid normalized name pair"
                    )

            # Need to migrate: check legacy value
            if isinstance(display, str):
                try:
                    norm = normalize_display_name(display)
                    fn, ln = _split(norm)
                    self.store.put(pid, {"first_name": fn, "last_name": ln})
                    migrated += 1
                except (ValueError, TypeError):
                    raise SchemaMismatch(
                        f"profile {pid} has an invalid legacy display_name"
                    )
            else:
                # No legacy value and no valid normalized pair
                raise SchemaMismatch(
                    f"profile {pid} has no usable representation"
                )

        # Determine new cursor and completeness
        if ids:
            new_cursor = ids[-1]
        else:
            new_cursor = cursor  # no ids to examine, cursor stays

        complete = new_cursor >= high_water

        # Atomically update the checkpoint
        with self.store.transaction():
            self.store.migration = MigrationStatus(
                MigrationPhase.BACKFILLING, new_cursor, high_water
            )

        return BackfillProgress(examined, migrated, new_cursor, complete)

    def finish(self) -> MigrationStatus:
        """Complete the migration: remove display_name, set schema version 2."""
        phase = self.store.migration.phase
        if phase == MigrationPhase.MODERN:
            # Idempotent
            return self.store.migration
        if phase != MigrationPhase.BACKFILLING:
            raise MigrationError(f"finish requires backfilling phase, current phase is {phase.value}")

        current_status = self.store.migration
        high_water = current_status.high_water
        cursor = current_status.cursor

        # Check all ids examined (cursor == high_water)
        if cursor != high_water:
            raise MigrationError(
                f"finish requires cursor ({cursor}) == high_water ({high_water})"
            )

        # Verify every current row has valid normalized fields
        all_ids = self.store.list_ids()
        for pid in all_ids:
            row = self.store.get(pid)
            if row is None:
                continue
            first = row.get("first_name")
            last = row.get("last_name")
            if not isinstance(first, str) or not isinstance(last, str):
                raise SchemaMismatch(f"profile {pid} missing valid normalized fields")
            if not self._is_valid_normalized(first, last):
                raise SchemaMismatch(f"profile {pid} has an invalid normalized name pair")

        # Atomically remove display_name from all rows, set schema version 2
        with self.store.transaction():
            for pid in all_ids:
                row = self.store.get(pid)
                if row is None:
                    continue
                # Keep first_name and last_name, remove display_name
                row.pop("display_name", None)
                self.store.put(pid, row)
            self.store.schema_version = 2
            self.store.migration = MigrationStatus(MigrationPhase.MODERN, high_water, high_water)

        return self.store.migration

    def rollback(self) -> MigrationStatus:
        """Rollback: convert all rows back to legacy shape."""
        phase = self.store.migration.phase
        if phase == MigrationPhase.LEGACY:
            # Idempotent no-op
            return self.store.migration

        if phase not in (MigrationPhase.BACKFILLING, MigrationPhase.MODERN):
            raise MigrationError(f"cannot rollback from phase {phase.value}")

        all_ids = self.store.list_ids()

        # First pass: determine display_name for each row
        legacy_rows: dict[int, dict[str, object]] = {}
        for pid in all_ids:
            row = self.store.get(pid)
            if row is None:
                continue

            first = row.get("first_name")
            last = row.get("last_name")
            display = row.get("display_name")

            if isinstance(first, str) and isinstance(last, str) and self._is_valid_normalized(first, last):
                # Use normalized fields to build display_name
                legacy_rows[pid] = {"display_name": encode_display_name(first, last)}
            elif isinstance(display, str):
                # Use legacy field, canonicalized
                try:
                    legacy_rows[pid] = {"display_name": normalize_display_name(display)}
                except (ValueError, TypeError):
                    raise SchemaMismatch(
                        f"profile {pid} has no usable representation for rollback"
                    )
            else:
                raise SchemaMismatch(
                    f"profile {pid} has no usable representation for rollback"
                )

        # Atomically apply rollback
        with self.store.transaction():
            for pid, lr in legacy_rows.items():
                self.store.put(pid, lr)
            # Remove normalized columns from any row that has them
            for pid in all_ids:
                row = self.store.get(pid)
                if row is None:
                    continue
                row.pop("first_name", None)
                row.pop("last_name", None)
            self.store.schema_version = 1
            self.store.migration = MigrationStatus(MigrationPhase.LEGACY, 0, 0)

        return self.store.migration

    @staticmethod
    def _is_valid_normalized(first: str, last: str) -> bool:
        """Check if a normalized name pair is valid per clause 7."""
        # first_name must be exactly one non-whitespace token
        if " " in first or first != " ".join(first.split()):
            return False
        if not first:
            return False
        # last_name is empty or equals joined form
        if last and last != " ".join(last.split()):
            return False
        return True


def _split(value: str) -> tuple[str, str]:
    """Split a canonical full name without losing remaining name tokens."""
    first, separator, rest = value.partition(" ")
    return first, rest if separator else ""
