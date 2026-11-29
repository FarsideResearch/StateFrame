"""In-memory document API used by the Vaultdocs exercise."""

from vaultdocs.audit import AuditEntry, AuditLog
from vaultdocs.batch import BatchDocumentAPI
from vaultdocs.document_api import DocumentAPI
from vaultdocs.identity import GroupDirectory, UserContext
from vaultdocs.models import Document, Folder, Page
from vaultdocs.storage import DocumentRepository

__all__ = [
    "AuditEntry",
    "AuditLog",
    "BatchDocumentAPI",
    "Document",
    "DocumentAPI",
    "DocumentRepository",
    "Folder",
    "GroupDirectory",
    "Page",
    "UserContext",
]
