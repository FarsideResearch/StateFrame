"""Public value objects used by the delivery service."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DeliveryError(Exception):
    """Base exception for expected service-level errors."""


class EndpointNotFound(DeliveryError):
    """Raised when an operation names an unknown endpoint."""


class InvalidEndpoint(DeliveryError):
    """Raised when endpoint configuration is not usable."""


class InvalidDelivery(DeliveryError):
    """Raised when an event cannot be represented as JSON."""


class DeliveryState(str, Enum):
    PENDING = "pending"
    IN_FLIGHT = "in_flight"
    DELIVERED = "delivered"
    FAILED = "failed"


@dataclass(frozen=True)
class Endpoint:
    """Destination and signing configuration for one subscriber."""

    endpoint_id: str
    url: str
    secret: str
    enabled: bool = True
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not self.endpoint_id.strip():
            raise InvalidEndpoint("endpoint_id must not be blank")
        if not self.url.startswith(("https://", "http://")):
            raise InvalidEndpoint("url must use http or https")
        if not self.secret:
            raise InvalidEndpoint("secret must not be blank")
        if self.timeout_seconds <= 0:
            raise InvalidEndpoint("timeout_seconds must be positive")


@dataclass
class Attempt:
    """Outcome of one HTTP request."""

    number: int
    started_at: float
    finished_at: float
    status_code: int | None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status_code is not None and 200 <= self.status_code < 300


@dataclass
class Delivery:
    """Persisted event targeted at exactly one endpoint."""

    delivery_id: str
    endpoint_id: str
    event_type: str
    payload: dict[str, Any]
    created_at: float
    sequence: int = 0
    state: DeliveryState = DeliveryState.PENDING
    attempts: list[Attempt] = field(default_factory=list)
    last_error: str | None = None

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)

    def clone(self) -> Delivery:
        """Return an independent value for callers of the store."""
        return Delivery(
            delivery_id=self.delivery_id,
            endpoint_id=self.endpoint_id,
            event_type=self.event_type,
            payload=_copy_json_object(self.payload),
            created_at=self.created_at,
            sequence=self.sequence,
            state=self.state,
            attempts=[
                Attempt(
                    number=item.number,
                    started_at=item.started_at,
                    finished_at=item.finished_at,
                    status_code=item.status_code,
                    error=item.error,
                )
                for item in self.attempts
            ],
            last_error=self.last_error,
        )


def _copy_json_object(value: dict[str, Any]) -> dict[str, Any]:
    """Copy JSON-shaped data without accepting arbitrary Python objects."""
    if not isinstance(value, dict):
        raise InvalidDelivery("payload must be a JSON object")
    try:
        import json

        copied = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise InvalidDelivery("payload must contain only finite JSON values") from exc
    if not isinstance(copied, dict):
        raise InvalidDelivery("payload must be a JSON object")
    return copied
