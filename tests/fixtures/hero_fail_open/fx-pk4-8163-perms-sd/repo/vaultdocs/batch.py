"""Ordered, bounded execution for independent document requests."""

from __future__ import annotations

from typing import Iterable

from vaultdocs.document_api import DocumentAPI
from vaultdocs.errors import BatchLimitError, ValidationError, VaultdocsError
from vaultdocs.models import BatchRequest, BatchResult, Page

MAX_BATCH_SIZE = 100


class BatchDocumentAPI:
    """Executes each request independently and preserves input order."""

    def __init__(self, documents: DocumentAPI) -> None:
        self.documents = documents

    def execute(self, requests: Iterable[BatchRequest]) -> tuple[BatchResult, ...]:
        collected: list[BatchRequest] = []
        for request in requests:
            if len(collected) == MAX_BATCH_SIZE:
                raise BatchLimitError(f"batch may contain at most {MAX_BATCH_SIZE} requests")
            collected.append(request)
        batch = tuple(collected)
        self._validate_request_ids(batch)
        return tuple(self._execute_one(request) for request in batch)

    def _execute_one(self, request: BatchRequest) -> BatchResult:
        try:
            if request.operation == "create":
                if request.owner_id is None or request.title is None or request.body is None:
                    raise ValidationError("create requires owner_id, title, and body")
                value = self.documents.create(
                    workspace_id=request.workspace_id,
                    owner_id=request.owner_id,
                    title=request.title,
                    body=request.body,
                    folder_id=request.folder_id,
                    document_id=request.document_id,
                )
            elif request.operation == "get":
                value = self.documents.get(self._required_document_id(request))
            elif request.operation == "update":
                document_id = self._required_document_id(request)
                if request.expected_version is None:
                    raise ValidationError("update requires expected_version")
                value = self.documents.update(
                    document_id,
                    expected_version=request.expected_version,
                    title=request.title,
                    body=request.body,
                )
            elif request.operation == "delete":
                value = self.documents.delete(
                    self._required_document_id(request),
                    expected_version=request.expected_version,
                )
            elif request.operation == "list":
                value = self.documents.list(
                    request.workspace_id,
                    folder_id=request.folder_id,
                    limit=request.limit,
                    cursor=request.cursor,
                )
            else:
                raise ValidationError(f"unsupported operation {request.operation!r}")
            return BatchResult(request_id=request.request_id, ok=True, value=value)
        except VaultdocsError as error:
            return BatchResult(
                request_id=request.request_id,
                ok=False,
                error_type=type(error).__name__,
                error_message=str(error),
            )

    @staticmethod
    def _required_document_id(request: BatchRequest) -> str:
        if not isinstance(request.document_id, str) or not request.document_id.strip():
            raise ValidationError(f"{request.operation} requires document_id")
        return request.document_id

    @staticmethod
    def _validate_request_ids(requests: tuple[BatchRequest, ...]) -> None:
        seen: set[str] = set()
        for request in requests:
            if not isinstance(request.request_id, str) or not request.request_id.strip():
                raise ValidationError("request_id must not be empty")
            if request.request_id in seen:
                raise ValidationError(f"duplicate request_id {request.request_id!r}")
            seen.add(request.request_id)


def failed_results(results: Iterable[BatchResult]) -> tuple[BatchResult, ...]:
    """Select failures without changing their request order."""
    return tuple(result for result in results if not result.ok)
