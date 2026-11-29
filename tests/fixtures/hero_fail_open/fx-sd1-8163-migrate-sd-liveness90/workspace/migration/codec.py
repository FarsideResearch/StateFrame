"""Canonical conversion between the legacy and normalized name shapes."""

from __future__ import annotations

from .types import SchemaMismatch


def normalize_display_name(value: str) -> str:
    """Collapse whitespace and trim both ends of a legacy full name."""
    if not isinstance(value, str):
        raise TypeError("display_name must be text")
    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError("display_name must contain at least one non-space character")
    return normalized


def decode_display_name(value: str) -> tuple[str, str]:
    """Split the first token from the remaining normalized name."""
    normalized = normalize_display_name(value)
    first, separator, rest = normalized.partition(" ")
    return first, rest if separator else ""


def encode_display_name(first_name: str, last_name: str) -> str:
    """Rebuild the canonical legacy representation from normalized fields."""
    if not isinstance(first_name, str) or not isinstance(last_name, str):
        raise TypeError("name fields must be text")
    first = " ".join(first_name.split())
    last = " ".join(last_name.split())
    if not first:
        raise ValueError("first_name must contain at least one non-space character")
    return " ".join(part for part in (first, last) if part)


def decode_row(row: dict[str, object]) -> tuple[str, str]:
    """Read either the old or normalized physical columns."""
    if "first_name" in row and "last_name" in row:
        first = row["first_name"]
        last = row["last_name"]
        if not isinstance(first, str) or not isinstance(last, str):
            raise SchemaMismatch("normalized name columns must be text")
        return first, last
    legacy = row.get("display_name")
    if isinstance(legacy, str):
        return decode_display_name(legacy)
    raise SchemaMismatch("row has neither a complete normalized name nor display_name")
