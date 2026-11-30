"""Data types shared by the migration components."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MigrationError(Exception):
    """Base exception for invalid migration operations."""


class ProfileNotFound(MigrationError):
    """Raised when a profile identifier is not present."""


class SchemaMismatch(MigrationError):
    """Raised when row contents do not match the active schema."""


class MigrationPhase(str, Enum):
    LEGACY = "legacy"
    BACKFILLING = "backfilling"
    MODERN = "modern"


@dataclass(frozen=True)
class Profile:
    """Public profile view independent from physical row layout."""

    profile_id: int
    first_name: str
    last_name: str

    @property
    def display_name(self) -> str:
        return " ".join(part for part in (self.first_name, self.last_name) if part)


@dataclass(frozen=True)
class MigrationStatus:
    """Persisted progress view for an offline migration."""

    phase: MigrationPhase
    cursor: int
    high_water: int


@dataclass(frozen=True)
class BackfillProgress:
    """Result of one bounded backfill call."""

    examined: int
    migrated: int
    cursor: int
    complete: bool


def validate_profile_id(profile_id: int) -> int:
    """Reject booleans and non-positive profile identifiers."""
    if isinstance(profile_id, bool) or not isinstance(profile_id, int) or profile_id <= 0:
        raise ValueError("profile_id must be a positive integer")
    return profile_id


def validate_name(value: str, field_name: str) -> str:
    """Require text while leaving canonicalization to the codec."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be text")
    return value
