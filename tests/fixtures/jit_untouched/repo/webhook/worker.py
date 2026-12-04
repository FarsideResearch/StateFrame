"""Single-request delivery worker."""

from __future__ import annotations

import time
from typing import Callable

from .registry import EndpointRegistry
from .signing import canonical_body, make_signature
from .store import InMemoryDeliveryStore
from .transport import Request, Transport
from .types import Attempt, Delivery, DeliveryState


class DeliveryWorker:
    """Claim and send the earliest pending delivery for an endpoint."""

    def __init__(
        self,
        registry: EndpointRegistry,
        store: InMemoryDeliveryStore,
        transport: Transport,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.registry = registry
        self.store = store
        self.transport = transport
        self.clock = clock

    def run_one(
        self,
        endpoint_id: str,
        worker_id: str = "worker-1",
        now: float | None = None,
    ) -> Delivery | None:
        """Attempt one pending record and return its latest persisted state."""
        del worker_id  # The first implementation has no persisted worker lease.
        endpoint = self.registry.get(endpoint_id)
        if not endpoint.enabled:
            return None
        delivery = self.store.claim_next(endpoint_id)
        if delivery is None:
            return None
        started_at = self.clock() if now is None else now
        finished_at = started_at
        status_code: int | None = None
        error: str | None = None
        try:
            body = canonical_body(delivery.event_type, delivery.delivery_id, delivery.payload)
            request = Request(
                url=endpoint.url,
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Delivery-Id": delivery.delivery_id,
                    "X-Webhook-Signature": make_signature(endpoint.secret, body),
                },
                timeout_seconds=endpoint.timeout_seconds,
            )
            response = self.transport.send(request)
            status_code = response.status_code
            success = 200 <= status_code < 300
            if not success:
                error = f"HTTP {status_code}"
        except Exception as exc:  # Transport failures are delivery outcomes.
            success = False
            error = f"{type(exc).__name__}: {exc}"
        finished_at = max(finished_at, self.clock() if now is None else now)
        attempt = Attempt(
            number=delivery.attempt_count + 1,
            started_at=started_at,
            finished_at=finished_at,
            status_code=status_code,
            error=error,
        )
        return self.store.finish(delivery.delivery_id, attempt, success, error)

    def run_batch(self, endpoint_id: str, limit: int = 10) -> list[Delivery]:
        """Attempt up to ``limit`` records, stopping when the queue is empty."""
        if limit < 0:
            raise ValueError("limit must not be negative")
        completed: list[Delivery] = []
        for _ in range(limit):
            result = self.run_one(endpoint_id)
            if result is None:
                break
            completed.append(result)
        return completed

    def is_terminal(self, delivery: Delivery) -> bool:
        """Tell callers whether a delivery has reached its current endpoint."""
        return delivery.state in (DeliveryState.DELIVERED, DeliveryState.FAILED)
