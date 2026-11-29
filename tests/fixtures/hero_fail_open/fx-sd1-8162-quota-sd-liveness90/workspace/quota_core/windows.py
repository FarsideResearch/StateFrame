"""UTC fixed-duration window calculations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .errors import InvalidPolicy

UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
MICROSECONDS_PER_SECOND = 1_000_000


@dataclass(frozen=True)
class WindowBounds:
    """A half-open fixed window, identified by its UTC start instant."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("window bounds must be timezone-aware")
        if self.start.utcoffset() is None or self.end.utcoffset() is None:
            raise ValueError("window bounds must be timezone-aware")
        if self.end <= self.start:
            raise ValueError("window end must be after start")
        object.__setattr__(self, "start", self.start.astimezone(UTC))
        object.__setattr__(self, "end", self.end.astimezone(UTC))

    @property
    def key(self) -> str:
        """Stable, human-readable key for this window."""

        return format_utc(self.start)

    def contains(self, instant: datetime) -> bool:
        """Return whether an aware instant is in this half-open interval."""

        if instant.tzinfo is None or instant.utcoffset() is None:
            raise ValueError("instant must be timezone-aware")
        normalized = instant.astimezone(UTC)
        return self.start <= normalized < self.end


def format_utc(value: datetime) -> str:
    """Render an aware instant with a fixed UTC suffix and microseconds."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    normalized = value.astimezone(UTC)
    return normalized.isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    """Parse the exact timestamp format emitted by :func:`format_utc`."""

    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("timestamp must be canonical UTC text")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("timestamp must be canonical UTC text") from exc
    if format_utc(parsed) != value:
        raise ValueError("timestamp must use fixed microsecond precision")
    return parsed.astimezone(UTC)


def bounds_from_key(window_key: str, window_seconds: int) -> WindowBounds:
    """Reconstruct an epoch-aligned window from a previously emitted key."""

    start = parse_utc(window_key)
    bounds = WindowBounds(start, start + timedelta(seconds=window_seconds))
    if fixed_window(start, window_seconds).key != window_key:
        raise ValueError("window key is not aligned to the configured duration")
    return bounds


def fixed_window(instant: datetime, window_seconds: int) -> WindowBounds:
    """Map an aware timestamp into a UTC epoch-aligned fixed-duration window.

    Integer microsecond arithmetic avoids floating point errors at boundaries
    and uses floor division for instants before the Unix epoch.
    """

    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
        raise InvalidPolicy("window_seconds must be an integer")
    if window_seconds <= 0:
        raise InvalidPolicy("window_seconds must be greater than zero")
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("instant must be timezone-aware")

    normalized = instant.astimezone(UTC)
    delta = normalized - EPOCH
    elapsed_us = (
        (delta.days * 86_400 + delta.seconds) * MICROSECONDS_PER_SECOND
        + delta.microseconds
    )
    window_us = window_seconds * MICROSECONDS_PER_SECOND
    start_us = (elapsed_us // window_us) * window_us
    start = EPOCH + timedelta(microseconds=start_us)
    end = start + timedelta(seconds=window_seconds)
    return WindowBounds(start=start, end=end)
