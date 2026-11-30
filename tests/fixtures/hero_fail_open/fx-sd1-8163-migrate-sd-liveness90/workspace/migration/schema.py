"""Schema metadata over the storage adapter."""

from __future__ import annotations

from .store import MemoryProfileStore


class SchemaCatalog:
    """Expose physical columns for the currently active schema version."""

    LEGACY_COLUMNS = ("profile_id", "display_name")
    MODERN_COLUMNS = ("profile_id", "first_name", "last_name")
    DUAL_COLUMNS = ("profile_id", "display_name", "first_name", "last_name")

    def __init__(self, store: MemoryProfileStore) -> None:
        self.store = store

    @property
    def version(self) -> int:
        return self.store.schema_version

    @property
    def columns(self) -> tuple[str, ...]:
        if self.store.migration.phase.value == "backfilling":
            return self.DUAL_COLUMNS
        if self.store.schema_version == 1:
            return self.LEGACY_COLUMNS
        return self.MODERN_COLUMNS

    def set_version(self, version: int) -> None:
        self.store.schema_version = version

    def has_column(self, column: str) -> bool:
        return column in self.columns

    def require_column(self, column: str) -> None:
        if not self.has_column(column):
            raise ValueError(f"column is not present in schema: {column}")
