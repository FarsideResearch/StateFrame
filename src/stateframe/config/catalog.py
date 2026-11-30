"""Load the installed configuration catalog without importing the runtime."""
from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType
from typing import Literal

SECTIONS = (
    "model", "limits", "context", "caching", "tools", "editing", "checks",
    "parallel", "chat", "speed", "storage", "observability", "security", "experimental",
)

# Older TOML spellings remain accepted after a public key is renamed.
KEY_ALIASES = {
    "tools.mutations": "mutations",
    "telemetry_disabled": "telemetry_export_enabled",
    "parallel_max_concurrency": "parallel_max_concurrent_subframes",
}

Scalar = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class Entry(Mapping[str, object]):
    """One setting, with the same field names as the JSON when read as a mapping."""

    key: str
    env: str | None
    cli: str | None
    old_env: tuple[str, ...]
    old_cli: tuple[str, ...]
    replaced_by: str | None
    type: str
    choices: tuple[Scalar, ...] | Mapping[str, Scalar]
    default: Scalar | tuple[Scalar, ...]
    meaning: str
    help: str
    class_: Literal["user", "advanced", "experimental", "internal"]
    status: Literal["on", "opt-in", "staged"]
    reason: str
    flip_release: str | None
    since: str
    needs: tuple[str, ...]
    section: int
    project_safe: bool
    cost_note: str

    @property
    def classification(self) -> str:
        return self.class_

    def __getitem__(self, field: str) -> object:
        if field not in _FIELDS:
            raise KeyError(field)
        return getattr(self, "class_" if field == "class" else field)

    def __iter__(self) -> Iterator[str]:
        return iter(_FIELDS)

    def __len__(self) -> int:
        return len(_FIELDS)


_FIELDS = tuple("class" if field.name == "class_" else field.name for field in fields(Entry))
_SEQUENCE_FIELDS = ("old_env", "old_cli", "needs")


@lru_cache(maxsize=1)
def _entries() -> tuple[Entry, ...]:
    rows = json.loads(files(__package__).joinpath("catalog.json").read_text(encoding="utf-8"))
    entries = []
    for row in rows:
        row["class_"] = row.pop("class")
        for field in _SEQUENCE_FIELDS:
            row[field] = tuple(row[field])
        choices = row["choices"]
        row["choices"] = MappingProxyType(choices) if isinstance(choices, dict) else tuple(choices)
        if isinstance(row["default"], list):
            row["default"] = tuple(row["default"])
        entries.append(Entry(**row))
    return tuple(entries)


def load() -> list[Entry]:
    """Return entries in catalog order."""
    return list(_entries())


@lru_cache(maxsize=1)
def _keys() -> dict[str, Entry]:
    return {entry.key: entry for entry in _entries()}


def by_key() -> dict[str, Entry]:
    """Return a key-to-entry index."""
    return _keys().copy()


def key_aliases() -> dict[str, Entry]:
    """Return deprecated TOML spellings mapped to their canonical entries."""
    entries = _keys()
    return {old: entries[new] for old, new in KEY_ALIASES.items() if new in entries}


@lru_cache(maxsize=1)
def _environment() -> dict[str, Entry]:
    return {name: entry for entry in _entries() for name in (entry.env, *entry.old_env) if name}


def by_env(name: str) -> Entry | None:
    """Look up an exact current or previous environment spelling."""
    return _environment().get(name)
