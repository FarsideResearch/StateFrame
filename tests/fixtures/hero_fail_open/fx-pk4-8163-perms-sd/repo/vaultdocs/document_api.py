"""Validated document operations over a repository."""

from __future__ import annotations

import uuid
from dataclasses import replace

from vaultdocs.audit import AuditLog
from vaultdocs.clock import Clock, SystemClock
from vaultdocs.errors import ValidationError
from vaultdocs.models import Document, Folder, Page
from vaultdocs.storage import DocumentRepository


class DocumentAPI:
    """Business API for workspace documents and their folder hierarchy."""

    def __init__(
        self,
        repository: DocumentRepository,
        audit: AuditLog,
        clock: Clock | None = None,
    ) -> None:
        self.repository = repository
        self.audit = audit
        self.clock = clock or SystemClock()

    def create_folder(
        self,
        *,
        workspace_id: str,
        name: str,
        parent_id: str | None = None,
        folder_id: str | None = None,
    ) -> Folder:
        value = Folder(
            folder_id=folder_id or self._new_id("folder"),
            workspace_id=workspace_id,
            name=name,
            parent_id=parent_id,
            created_at_ms=self.clock.now_ms(),
        )
        stored = self.repository.put_folder(value)
        self.audit.append(
            event_kind="document_activity",
            workspace_id=workspace_id,
            actor_id="system",
            resource_id=stored.folder_id,
            action="create_folder",
            outcome="success",
            details={"parent_id": parent_id or ""},
        )
        return stored

    def create(
        self,
        *,
        workspace_id: str,
        owner_id: str,
        title: str,
        body: str,
        folder_id: str | None = None,
        document_id: str | None = None,
    ) -> Document:
        self._validate_content(title, body)
        now_ms = self.clock.now_ms()
        document = Document(
            document_id=document_id or self._new_id("doc"),
            workspace_id=workspace_id,
            owner_id=owner_id,
            folder_id=folder_id,
            title=title,
            body=body,
            version=1,
            created_at_ms=now_ms,
            updated_at_ms=now_ms,
        )
        stored = self.repository.put_document(document)
        self._record(stored, "create")
        return stored

    def get(self, document_id: str) -> Document:
        document = self.repository.get_document(document_id)
        self._record(document, "read")
        return document

    def update(
        self,
        document_id: str,
        *,
        expected_version: int,
        title: str | None = None,
        body: str | None = None,
        folder_id: str | None = None,
        move: bool = False,
    ) -> Document:
        if title is None and body is None and not move:
            raise ValidationError("update requires title, body, or move=True")
        current = self.repository.get_document(document_id)
        next_title = current.title if title is None else title
        next_body = current.body if body is None else body
        self._validate_content(next_title, next_body)
        next_folder = folder_id if move else current.folder_id
        updated = replace(
            current,
            title=next_title,
            body=next_body,
            folder_id=next_folder,
            version=current.version + 1,
            updated_at_ms=self.clock.now_ms(),
        )
        stored = self.repository.replace_document(updated, expected_version)
        self._record(stored, "update")
        return stored

    def delete(self, document_id: str, *, expected_version: int | None = None) -> Document:
        removed = self.repository.delete_document(document_id, expected_version)
        self._record(removed, "delete")
        return removed

    def list(
        self,
        workspace_id: str,
        *,
        folder_id: str | None = None,
        include_descendants: bool = False,
        limit: int = 100,
        cursor: str | None = None,
    ) -> Page:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ValidationError("limit must be between 1 and 500")
        docs = self.repository.list_documents(
            workspace_id,
            folder_id=folder_id,
            include_descendants=include_descendants,
        )
        start = self._cursor_offset(cursor, len(docs))
        selected = docs[start : start + limit]
        next_offset = start + len(selected)
        next_cursor = str(next_offset) if next_offset < len(docs) else None
        self.audit.append(
            event_kind="document_activity",
            workspace_id=workspace_id,
            actor_id="system",
            resource_id=folder_id,
            action="list",
            outcome="success",
            details={"count": len(selected)},
        )
        return Page(items=selected, next_cursor=next_cursor)

    def folder(self, folder_id: str) -> Folder:
        return self.repository.get_folder(folder_id)

    def folders(self, workspace_id: str) -> tuple[Folder, ...]:
        return self.repository.list_folders(workspace_id)

    def folder_ancestry(self, folder_id: str) -> tuple[Folder, ...]:
        return self.repository.ancestors_of(folder_id)

    def document_count(self, workspace_id: str) -> int:
        return self.repository.count_documents(workspace_id)

    def _record(self, document: Document, action: str) -> None:
        self.audit.append(
            event_kind="document_activity",
            workspace_id=document.workspace_id,
            actor_id=document.owner_id,
            resource_id=document.document_id,
            action=action,
            outcome="success",
            details={"version": document.version},
        )

    @staticmethod
    def _validate_content(title: str, body: str) -> None:
        if not isinstance(title, str) or not title.strip():
            raise ValidationError("title must be a non-empty string")
        if not isinstance(body, str):
            raise ValidationError("body must be a string")

    @staticmethod
    def _cursor_offset(cursor: str | None, item_count: int) -> int:
        if cursor is None:
            return 0
        if not isinstance(cursor, str):
            raise ValidationError("cursor must be a non-negative integer string")
        try:
            offset = int(cursor)
        except (TypeError, ValueError) as error:
            raise ValidationError("cursor must be a non-negative integer string") from error
        if offset < 0 or offset > item_count:
            raise ValidationError("cursor is outside the result set")
        return offset

    @staticmethod
    def _new_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex}"
