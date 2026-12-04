"""Application operations for creating and reading deliveries."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from .registry import EndpointRegistry
from .store import InMemoryDeliveryStore
from .types import Delivery, DeliveryError, DeliveryState


class DeliveryService:
    """Validate events and persist one delivery per endpoint submission."""

    def __init__(
        self,
        registry: EndpointRegistry,
        store: InMemoryDeliveryStore,
        clock: Callable[[], float] = time.time,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self.registry = registry
        self.store = store
        self.clock = clock
        self.id_factory = id_factory or (lambda: str(uuid.uuid4()))

    def enqueue(
        self,
        endpoint_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> Delivery:
        """Create a pending delivery for an enabled endpoint."""
        endpoint = self.registry.get(endpoint_id)
        if not endpoint.enabled:
            raise DeliveryError(f"endpoint is disabled: {endpoint_id}")
        if not event_type or not event_type.strip():
            raise DeliveryError("event_type must not be blank")
        delivery = Delivery(
            delivery_id=self.id_factory(),
            endpoint_id=endpoint_id,
            event_type=event_type,
            payload=payload,
            created_at=self.clock(),
        )
        return self.store.insert(delivery)

    def get(self, delivery_id: str) -> Delivery | None:
        """Read one delivery by public identifier."""
        return self.store.get(delivery_id)

    def list_for_endpoint(self, endpoint_id: str) -> list[Delivery]:
        """Return all deliveries for a configured endpoint."""
        self.registry.get(endpoint_id)
        return self.store.list_endpoint(endpoint_id)

    def pending_count(self, endpoint_id: str) -> int:
        """Count deliveries still waiting for an initial attempt."""
        records = self.list_for_endpoint(endpoint_id)
        return sum(1 for item in records if item.state == DeliveryState.PENDING)
