"""Minimal transport contracts and deterministic test transport."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Lock


@dataclass(frozen=True)
class Request:
    """HTTP request fields consumed by a transport adapter."""

    url: str
    body: bytes
    headers: dict[str, str]
    timeout_seconds: float


@dataclass(frozen=True)
class HttpResponse:
    """Response status returned by a transport adapter."""

    status_code: int
    body: bytes = b""


class Transport:
    """Structural base class for request senders."""

    def send(self, request: Request) -> HttpResponse:
        raise NotImplementedError


@dataclass
class ScriptedTransport(Transport):
    """Return queued outcomes and record requests without network access."""

    outcomes: list[HttpResponse | Exception] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._outcomes = deque(self.outcomes)
        self._requests: list[Request] = []
        self._lock = Lock()

    @property
    def requests(self) -> list[Request]:
        with self._lock:
            return list(self._requests)

    def queue(self, outcome: HttpResponse | Exception) -> None:
        """Add an outcome after construction."""
        with self._lock:
            self._outcomes.append(outcome)

    def send(self, request: Request) -> HttpResponse:
        """Record the request before returning or raising its scripted result."""
        with self._lock:
            self._requests.append(request)
            if not self._outcomes:
                outcome: HttpResponse | Exception = HttpResponse(204)
            else:
                outcome = self._outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
