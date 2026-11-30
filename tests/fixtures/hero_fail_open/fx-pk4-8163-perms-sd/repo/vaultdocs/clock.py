"""Clock helpers shared by audit and document services."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """A source of integer milliseconds since the Unix epoch."""

    def now_ms(self) -> int:
        """Return the current time in milliseconds."""


class SystemClock:
    """Production clock implementation."""

    def now_ms(self) -> int:
        return time.time_ns() // 1_000_000


class FixedClock:
    """Mutable deterministic clock for tests and local simulations."""

    def __init__(self, initial_ms: int) -> None:
        self._value = initial_ms

    def now_ms(self) -> int:
        return self._value

    def set(self, value_ms: int) -> None:
        self._value = value_ms

    def advance(self, delta_ms: int) -> None:
        if delta_ms < 0:
            raise ValueError("clock cannot move backwards through advance")
        self._value += delta_ms
