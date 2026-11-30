"""Validated account quota policy values."""

from __future__ import annotations

from dataclasses import dataclass

from .errors import InvalidPolicy


@dataclass(frozen=True)
class QuotaPolicy:
    """A fixed limit applied independently in each UTC-aligned time window."""

    limit: int
    window_seconds: int

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int):
            raise InvalidPolicy("limit must be an integer")
        if self.limit < 0:
            raise InvalidPolicy("limit cannot be negative")
        if isinstance(self.window_seconds, bool) or not isinstance(
            self.window_seconds, int
        ):
            raise InvalidPolicy("window_seconds must be an integer")
        if self.window_seconds <= 0:
            raise InvalidPolicy("window_seconds must be greater than zero")
