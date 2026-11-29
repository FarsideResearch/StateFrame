"""Clock injection and UTC normalization helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from .errors import QuotaError

Clock = Callable[[], datetime]


class InvalidClockValue(QuotaError, ValueError):
    """The supplied clock returned a naive or non-datetime value."""


def utc_now() -> datetime:
    """Return an aware UTC timestamp suitable for deterministic injection."""

    return datetime.now(timezone.utc)


def read_utc(clock: Clock) -> datetime:
    """Read an injected clock once and normalize its aware result to UTC."""

    value = clock()
    if not isinstance(value, datetime):
        raise InvalidClockValue("clock must return a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise InvalidClockValue("clock must return a timezone-aware datetime")
    return value.astimezone(timezone.utc)
