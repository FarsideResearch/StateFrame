"""Immutable values shared by quota policy, storage, and reporting layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Mapping

from .windows import format_utc

ALLOWED_STATUSES = frozenset({"reserved", "committed", "released", "expired"})


@dataclass(frozen=True)
class WindowUsage:
    """Committed units recorded for a single window."""

    window_key: str
    used: int

    def __post_init__(self) -> None:
        if not self.window_key:
            raise ValueError("window_key cannot be empty")
        if isinstance(self.used, bool) or not isinstance(self.used, int) or self.used < 0:
            raise ValueError("used must be a non-negative integer")


@dataclass(frozen=True)
class Reservation:
    """Immutable record of a capacity reservation for one account and window."""

    reservation_id: str
    request_id: str
    account_id: str
    window_key: str
    amount: int
    created_at: datetime
    expires_at: datetime
    status: str
    refunded_amount: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.reservation_id, str) or not self.reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.account_id, str) or not self.account_id.strip():
            raise ValueError("account_id must be a non-empty string")
        if not isinstance(self.window_key, str) or not self.window_key:
            raise ValueError("window_key must be a non-empty string")
        if isinstance(self.amount, bool) or not isinstance(self.amount, int) or self.amount <= 0:
            raise ValueError("amount must be a positive integer")
        if isinstance(self.refunded_amount, bool) or not isinstance(self.refunded_amount, int) or self.refunded_amount < 0:
            raise ValueError("refunded_amount must be a non-negative integer")
        if self.refunded_amount > self.amount:
            raise ValueError("refunded_amount cannot exceed amount")
        for value in (self.created_at, self.expires_at):
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("timestamps must be timezone-aware datetimes")
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be after created_at")
        if self.status not in ALLOWED_STATUSES:
            raise ValueError(f"status must be one of {ALLOWED_STATUSES}")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))
        object.__setattr__(self, "expires_at", self.expires_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class CommitReceipt:
    """Immutable receipt from a successful commit operation."""

    reservation_id: str
    account_id: str
    amount: int
    committed_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.reservation_id, str) or not self.reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        if not isinstance(self.account_id, str) or not self.account_id.strip():
            raise ValueError("account_id must be a non-empty string")
        if isinstance(self.amount, bool) or not isinstance(self.amount, int) or self.amount <= 0:
            raise ValueError("amount must be a positive integer")
        if not isinstance(self.committed_at, datetime) or self.committed_at.tzinfo is None or self.committed_at.utcoffset() is None:
            raise ValueError("committed_at must be timezone-aware")
        object.__setattr__(self, "committed_at", self.committed_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RefundReceipt:
    """Immutable receipt from a successful refund operation."""

    reservation_id: str
    account_id: str
    amount: int
    refunded_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.reservation_id, str) or not self.reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        if not isinstance(self.account_id, str) or not self.account_id.strip():
            raise ValueError("account_id must be a non-empty string")
        if isinstance(self.amount, bool) or not isinstance(self.amount, int) or self.amount <= 0:
            raise ValueError("amount must be a positive integer")
        if not isinstance(self.refunded_at, datetime) or self.refunded_at.tzinfo is None or self.refunded_at.utcoffset() is None:
            raise ValueError("refunded_at must be timezone-aware")
        object.__setattr__(self, "refunded_at", self.refunded_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class AccountState:
    """Immutable store value containing an account's historical window totals and reservations."""

    windows: Mapping[str, WindowUsage] = field(default_factory=dict)
    reservations: Mapping[str, Reservation] = field(default_factory=dict)
    reserve_keys: Mapping[str, str] = field(default_factory=dict)
    commit_keys: Mapping[str, CommitReceipt] = field(default_factory=dict)
    refund_keys: Mapping[str, RefundReceipt] = field(default_factory=dict)

    def __post_init__(self) -> None:
        copied_windows: dict[str, WindowUsage] = {}
        for key, value in self.windows.items():
            if not isinstance(key, str) or not isinstance(value, WindowUsage):
                raise TypeError("windows must map string keys to WindowUsage")
            if key != value.window_key:
                raise ValueError("window map key must match WindowUsage.window_key")
            copied_windows[key] = value
        object.__setattr__(self, "windows", MappingProxyType(copied_windows))

        copied_reservations: dict[str, Reservation] = {}
        for key, value in self.reservations.items():
            if not isinstance(key, str):
                raise TypeError("reservations must map string keys to Reservation")
            if not isinstance(value, Reservation):
                raise TypeError("reservation values must be Reservation instances")
            copied_reservations[key] = value
        object.__setattr__(self, "reservations", MappingProxyType(copied_reservations))

        copied_reserve_keys: dict[str, str] = {}
        for key, value in self.reserve_keys.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("reserve_keys must map string to string")
            copied_reserve_keys[key] = value
        object.__setattr__(self, "reserve_keys", MappingProxyType(copied_reserve_keys))

        copied_commit_keys: dict[str, CommitReceipt] = {}
        for key, value in self.commit_keys.items():
            if not isinstance(key, str) or not isinstance(value, CommitReceipt):
                raise TypeError("commit_keys must map string to CommitReceipt")
            copied_commit_keys[key] = value
        object.__setattr__(self, "commit_keys", MappingProxyType(copied_commit_keys))

        copied_refund_keys: dict[str, RefundReceipt] = {}
        for key, value in self.refund_keys.items():
            if not isinstance(key, str) or not isinstance(value, RefundReceipt):
                raise TypeError("refund_keys must map string to RefundReceipt")
            copied_refund_keys[key] = value
        object.__setattr__(self, "refund_keys", MappingProxyType(copied_refund_keys))

    def usage_for(self, window_key: str) -> int:
        """Return zero for a window without a stored charge."""

        usage = self.windows.get(window_key)
        return usage.used if usage is not None else 0

    def with_usage(self, window_key: str, used: int) -> AccountState:
        """Return a new account state with one window total replaced."""

        updated = dict(self.windows)
        updated[window_key] = WindowUsage(window_key=window_key, used=used)
        return AccountState(
            windows=updated,
            reservations=self.reservations,
            reserve_keys=self.reserve_keys,
            commit_keys=self.commit_keys,
            refund_keys=self.refund_keys,
        )

    def with_reservations(
        self,
        reservations: Mapping[str, Reservation] | None = None,
        reserve_keys: Mapping[str, str] | None = None,
        commit_keys: Mapping[str, CommitReceipt] | None = None,
        refund_keys: Mapping[str, RefundReceipt] | None = None,
    ) -> AccountState:
        """Return a new account state with updated reservation data."""

        return AccountState(
            windows=self.windows,
            reservations=reservations if reservations is not None else self.reservations,
            reserve_keys=reserve_keys if reserve_keys is not None else self.reserve_keys,
            commit_keys=commit_keys if commit_keys is not None else self.commit_keys,
            refund_keys=refund_keys if refund_keys is not None else self.refund_keys,
        )

    def ordered_windows(self) -> tuple[WindowUsage, ...]:
        """Return recorded windows in chronological key order."""

        return tuple(self.windows[key] for key in sorted(self.windows))


@dataclass(frozen=True)
class QuotaSnapshot:
    """Read-only view of one account's current quota window."""

    account_id: str
    window_key: str
    window_start: datetime
    window_end: datetime
    limit: int
    used: int
    committed: int = 0
    reserved: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.account_id, str) or not self.account_id.strip():
            raise ValueError("account_id must be a non-empty string")
        if not isinstance(self.window_key, str) or not self.window_key:
            raise ValueError("window_key must be a non-empty string")
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if isinstance(self.used, bool) or not isinstance(self.used, int) or self.used < 0:
            raise ValueError("used must be a non-negative integer")
        if isinstance(self.committed, bool) or not isinstance(self.committed, int) or self.committed < 0:
            raise ValueError("committed must be a non-negative integer")
        if isinstance(self.reserved, bool) or not isinstance(self.reserved, int) or self.reserved < 0:
            raise ValueError("reserved must be a non-negative integer")
        for value in (self.window_start, self.window_end):
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("window bounds must be timezone-aware datetimes")
        if format_utc(self.window_start) != self.window_key:
            raise ValueError("window_key must match the UTC window start")
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        object.__setattr__(self, "window_start", self.window_start.astimezone(timezone.utc))
        object.__setattr__(self, "window_end", self.window_end.astimezone(timezone.utc))

    @property
    def remaining(self) -> int:
        """Units that may still be charged in this window."""

        return max(0, self.limit - self.committed - self.reserved)

    @property
    def exhausted(self) -> bool:
        """Whether no units remain available."""

        return self.remaining == 0
