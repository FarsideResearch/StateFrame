"""Thread-safe in-memory document and folder repository."""

from __future__ import annotations

from threading import RLock
from typing import Iterable

from vaultdocs.errors import ConflictError, NotFoundError, ValidationError, WorkspaceMismatchError
from vaultdocs.models import Document, Folder


class DocumentRepository:
    """Stores immutable records and enforces workspace-local relationships."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._documents: dict[str, Document] = {}
        self._folders: dict[str, Folder] = {}

    def put_folder(self, folder: Folder) -> Folder:
        self._validate_identifier(folder.folder_id, "folder_id")
        self._validate_identifier(folder.workspace_id, "workspace_id")
        if not folder.name.strip():
            raise ValidationError("folder name must not be empty")
        with self._lock:
            if folder.parent_id is not None:
                parent = self._folders.get(folder.parent_id)
                if parent is None:
                    raise NotFoundError(f"parent folder {folder.parent_id!r} was not found")
                if parent.workspace_id != folder.workspace_id:
                    raise WorkspaceMismatchError("parent folder belongs to another workspace")
                if self._is_descendant_locked(folder.parent_id, folder.folder_id):
                    raise ConflictError("folder cannot be moved beneath its descendant")
            existing = self._folders.get(folder.folder_id)
            if existing is not None:
                if existing.workspace_id != folder.workspace_id:
                    raise WorkspaceMismatchError("folder ID is already used in another workspace")
                if existing != folder:
                    raise ConflictError(f"folder {folder.folder_id!r} already exists")
                return existing
            self._folders[folder.folder_id] = folder
            return folder

    def get_folder(self, folder_id: str) -> Folder:
        with self._lock:
            folder = self._folders.get(folder_id)
            if folder is None:
                raise NotFoundError(f"folder {folder_id!r} was not found")
            return folder

    def put_document(self, document: Document) -> Document:
        self._validate_identifier(document.document_id, "document_id")
        self._validate_identifier(document.workspace_id, "workspace_id")
        self._validate_identifier(document.owner_id, "owner_id")
        if document.version < 1:
            raise ValidationError("document version must be positive")
        with self._lock:
            if document.folder_id is not None:
                folder = self._folders.get(document.folder_id)
                if folder is None:
                    raise NotFoundError(f"folder {document.folder_id!r} was not found")
                if folder.workspace_id != document.workspace_id:
                    raise WorkspaceMismatchError("document folder belongs to another workspace")
            existing = self._documents.get(document.document_id)
            if existing is not None:
                if existing.workspace_id != document.workspace_id:
                    raise WorkspaceMismatchError("document ID is already used in another workspace")
                if existing != document:
                    raise ConflictError(f"document {document.document_id!r} already exists")
                return existing
            self._documents[document.document_id] = document
            return document

    def get_document(self, document_id: str) -> Document:
        with self._lock:
            document = self._documents.get(document_id)
            if document is None:
                raise NotFoundError(f"document {document_id!r} was not found")
            return document

    def replace_document(self, document: Document, expected_version: int) -> Document:
        with self._lock:
            current = self._documents.get(document.document_id)
            if current is None:
                raise NotFoundError(f"document {document.document_id!r} was not found")
            if current.workspace_id != document.workspace_id:
                raise WorkspaceMismatchError("document workspace cannot change")
            if current.version != expected_version:
                raise ConflictError(
                    f"document version is {current.version}, expected {expected_version}"
                )
            if document.version != current.version + 1:
                raise ValidationError("replacement version must increase by one")
            if document.folder_id is not None:
                folder = self._folders.get(document.folder_id)
                if folder is None:
                    raise NotFoundError(f"folder {document.folder_id!r} was not found")
                if folder.workspace_id != document.workspace_id:
                    raise WorkspaceMismatchError("document folder belongs to another workspace")
            self._documents[document.document_id] = document
            return document

    def delete_document(self, document_id: str, expected_version: int | None = None) -> Document:
        with self._lock:
            current = self._documents.get(document_id)
            if current is None:
                raise NotFoundError(f"document {document_id!r} was not found")
            if expected_version is not None and current.version != expected_version:
                raise ConflictError(
                    f"document version is {current.version}, expected {expected_version}"
                )
            del self._documents[document_id]
            return current

    def list_documents(
        self,
        workspace_id: str,
        *,
        folder_id: str | None = None,
        include_descendants: bool = False,
    ) -> tuple[Document, ...]:
        with self._lock:
            if folder_id is not None:
                folder = self._folders.get(folder_id)
                if folder is None:
                    raise NotFoundError(f"folder {folder_id!r} was not found")
                if folder.workspace_id != workspace_id:
                    raise WorkspaceMismatchError("folder belongs to another workspace")
            folders = {folder_id} if folder_id is not None else {None}
            if folder_id is not None and include_descendants:
                folders.update(self._descendant_ids_locked(folder_id))
            return tuple(
                sorted(
                    (
                        document
                        for document in self._documents.values()
                        if document.workspace_id == workspace_id and document.folder_id in folders
                    ),
                    key=lambda document: document.document_id,
                )
            )

    def list_folders(self, workspace_id: str) -> tuple[Folder, ...]:
        with self._lock:
            return tuple(
                sorted(
                    (folder for folder in self._folders.values() if folder.workspace_id == workspace_id),
                    key=lambda folder: folder.folder_id,
                )
            )

    def ancestors_of(self, folder_id: str) -> tuple[Folder, ...]:
        """Return parents from nearest to farthest, excluding the folder itself."""
        with self._lock:
            folder = self._folders.get(folder_id)
            if folder is None:
                raise NotFoundError(f"folder {folder_id!r} was not found")
            ancestors: list[Folder] = []
            parent_id = folder.parent_id
            visited = {folder_id}
            while parent_id is not None:
                if parent_id in visited:
                    raise ConflictError("folder ancestry contains a cycle")
                visited.add(parent_id)
                parent = self._folders.get(parent_id)
                if parent is None:
                    raise NotFoundError(f"parent folder {parent_id!r} was not found")
                ancestors.append(parent)
                parent_id = parent.parent_id
            return tuple(ancestors)

    def descendants_of(self, folder_id: str) -> tuple[Folder, ...]:
        with self._lock:
            if folder_id not in self._folders:
                raise NotFoundError(f"folder {folder_id!r} was not found")
            ids = self._descendant_ids_locked(folder_id)
            return tuple(self._folders[item] for item in sorted(ids))

    def all_document_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._documents))

    def count_documents(self, workspace_id: str) -> int:
        with self._lock:
            return sum(doc.workspace_id == workspace_id for doc in self._documents.values())

    def clear_workspace(self, workspace_id: str) -> tuple[str, ...]:
        """Remove workspace documents and empty folders; return removed document IDs."""
        with self._lock:
            removed = tuple(
                sorted(
                    document_id
                    for document_id, document in self._documents.items()
                    if document.workspace_id == workspace_id
                )
            )
            for document_id in removed:
                del self._documents[document_id]
            folder_ids = [
                folder_id
                for folder_id, folder in self._folders.items()
                if folder.workspace_id == workspace_id
            ]
            for folder_id in sorted(folder_ids, reverse=True):
                del self._folders[folder_id]
            return removed

    def _descendant_ids_locked(self, folder_id: str) -> set[str]:
        found: set[str] = set()
        frontier = [folder_id]
        while frontier:
            current = frontier.pop()
            children = [
                item.folder_id
                for item in self._folders.values()
                if item.parent_id == current and item.folder_id not in found
            ]
            found.update(children)
            frontier.extend(children)
        return found

    def _is_descendant_locked(self, folder_id: str, candidate_id: str) -> bool:
        return candidate_id in self._descendant_ids_locked(folder_id)

    @staticmethod
    def _validate_identifier(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{field_name} must be a non-empty string")


def documents_by_owner(documents: Iterable[Document], owner_id: str) -> tuple[Document, ...]:
    """Return a stable subset useful to service integrations."""
    return tuple(sorted((doc for doc in documents if doc.owner_id == owner_id), key=lambda doc: doc.document_id))
