"""Immutable public values for documents and batch operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, TypeAlias


@dataclass(frozen=True, slots=True)
class Folder:
    folder_id: str
    workspace_id: str
    name: str
    parent_id: str | None
    created_at_ms: int


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    workspace_id: str
    owner_id: str
    folder_id: str | None
    title: str
    body: str
    version: int
    created_at_ms: int
    updated_at_ms: int


@dataclass(frozen=True, slots=True)
class Page:
    items: tuple[Document, ...]
    next_cursor: str | None


Operation = Literal["create", "get", "update", "delete", "list"]
BatchValue: TypeAlias = Document | Page | None


@dataclass(frozen=True, slots=True)
class BatchRequest:
    request_id: str
    operation: Operation
    workspace_id: str
    document_id: str | None = None
    folder_id: str | None = None
    owner_id: str | None = None
    title: str | None = None
    body: str | None = None
    expected_version: int | None = None
    limit: int = 100
    cursor: str | None = None


@dataclass(frozen=True, slots=True)
class BatchResult:
    request_id: str
    ok: bool
    value: BatchValue = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class AuditEntry:
    sequence: int
    occurred_at_ms: int
    event_kind: str
    workspace_id: str
    actor_id: str
    resource_id: str | None
    action: str
    outcome: str
    details: Mapping[str, str | int | bool | tuple[str, ...]]
