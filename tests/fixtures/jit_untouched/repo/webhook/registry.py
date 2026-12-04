"""Endpoint registration and lookup."""

from __future__ import annotations

from threading import RLock

from .types import Endpoint, EndpointNotFound


class EndpointRegistry:
    """A small registry whose updates are atomic for worker threads."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._endpoints: dict[str, Endpoint] = {}

    def register(self, endpoint: Endpoint) -> Endpoint:
        """Create a new endpoint; replacing one requires an explicit update."""
        with self._lock:
            if endpoint.endpoint_id in self._endpoints:
                raise ValueError(f"endpoint already exists: {endpoint.endpoint_id}")
            self._endpoints[endpoint.endpoint_id] = endpoint
            return endpoint

    def update(self, endpoint: Endpoint) -> Endpoint:
        """Replace endpoint configuration while retaining its identity."""
        with self._lock:
            if endpoint.endpoint_id not in self._endpoints:
                raise EndpointNotFound(endpoint.endpoint_id)
            self._endpoints[endpoint.endpoint_id] = endpoint
            return endpoint

    def get(self, endpoint_id: str) -> Endpoint:
        """Return an endpoint or raise a typed lookup error."""
        with self._lock:
            endpoint = self._endpoints.get(endpoint_id)
            if endpoint is None:
                raise EndpointNotFound(endpoint_id)
            return endpoint

    def maybe_get(self, endpoint_id: str) -> Endpoint | None:
        """Return a configured endpoint if present."""
        with self._lock:
            return self._endpoints.get(endpoint_id)

    def remove(self, endpoint_id: str) -> Endpoint:
        """Remove and return one endpoint."""
        with self._lock:
            endpoint = self._endpoints.pop(endpoint_id, None)
            if endpoint is None:
                raise EndpointNotFound(endpoint_id)
            return endpoint

    def list(self, enabled_only: bool = False) -> list[Endpoint]:
        """Return endpoints in deterministic identifier order."""
        with self._lock:
            result = sorted(self._endpoints.values(), key=lambda item: item.endpoint_id)
            if enabled_only:
                result = [item for item in result if item.enabled]
            return list(result)

    def __len__(self) -> int:
        with self._lock:
            return len(self._endpoints)
