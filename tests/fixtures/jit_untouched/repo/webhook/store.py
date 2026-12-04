"""Thread-safe in-memory persistence for deliveries."""

from __future__ import annotations

from threading import RLock

from .types import Attempt, Delivery, DeliveryState


class InMemoryDeliveryStore:
    """Store deliveries and allocate an endpoint-local sequence number."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._deliveries: dict[str, Delivery] = {}
        self._next_sequence: dict[str, int] = {}

    def insert(self, delivery: Delivery) -> Delivery:
        """Insert a new record, assigning a monotonic endpoint sequence."""
        with self._lock:
            if delivery.delivery_id in self._deliveries:
                raise ValueError(f"duplicate delivery id: {delivery.delivery_id}")
            sequence = self._next_sequence.get(delivery.endpoint_id, 1)
            stored = delivery.clone()
            stored.sequence = sequence
            self._deliveries[stored.delivery_id] = stored
            self._next_sequence[stored.endpoint_id] = sequence + 1
            return stored.clone()

    def get(self, delivery_id: str) -> Delivery | None:
        """Read a detached copy of one delivery."""
        with self._lock:
            delivery = self._deliveries.get(delivery_id)
            return delivery.clone() if delivery is not None else None

    def list_endpoint(self, endpoint_id: str) -> list[Delivery]:
        """List all records in the order in which they were accepted."""
        with self._lock:
            records = [
                delivery
                for delivery in self._deliveries.values()
                if delivery.endpoint_id == endpoint_id
            ]
            records.sort(key=lambda item: item.sequence)
            return [item.clone() for item in records]

    def claim_next(self, endpoint_id: str) -> Delivery | None:
        """Mark the earliest pending item in flight for a worker."""
        with self._lock:
            candidates = [
                item
                for item in self._deliveries.values()
                if item.endpoint_id == endpoint_id and item.state == DeliveryState.PENDING
            ]
            if not candidates:
                return None
            item = min(candidates, key=lambda value: value.sequence)
            item.state = DeliveryState.IN_FLIGHT
            return item.clone()

    def finish(
        self,
        delivery_id: str,
        attempt: Attempt,
        success: bool,
        error: str | None = None,
    ) -> Delivery:
        """Record the request outcome and move it to a terminal state."""
        with self._lock:
            item = self._deliveries.get(delivery_id)
            if item is None:
                raise KeyError(delivery_id)
            if item.state != DeliveryState.IN_FLIGHT:
                raise ValueError("delivery is not in flight")
            if attempt.number != len(item.attempts) + 1:
                raise ValueError("attempt number is not consecutive")
            item.attempts.append(attempt)
            item.last_error = error
            item.state = DeliveryState.DELIVERED if success else DeliveryState.FAILED
            return item.clone()

    def count(self, endpoint_id: str | None = None) -> int:
        """Return total or endpoint-specific record count."""
        with self._lock:
            if endpoint_id is None:
                return len(self._deliveries)
            return sum(1 for item in self._deliveries.values() if item.endpoint_id == endpoint_id)

    def state_counts(self, endpoint_id: str) -> dict[DeliveryState, int]:
        """Return a stable snapshot of state totals for diagnostics."""
        with self._lock:
            counts = {state: 0 for state in DeliveryState}
            for item in self._deliveries.values():
                if item.endpoint_id == endpoint_id:
                    counts[item.state] += 1
            return counts
