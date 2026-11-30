"""Domain errors raised by quota configuration and accounting operations."""

from __future__ import annotations


class QuotaError(Exception):
    """Base class for errors callers may handle as quota-domain outcomes."""


class InvalidAccount(QuotaError, ValueError):
    """An account identifier is empty or is not a string."""


class InvalidAmount(QuotaError, ValueError):
    """A quota amount is not a positive integer."""


class InvalidPolicy(QuotaError, ValueError):
    """A quota policy has an invalid limit or window length."""


class InvalidReservation(QuotaError, ValueError):
    """A reservation identifier is empty, whitespace-only, or unknown."""


class QuotaExceeded(QuotaError):
    """A requested charge would exceed the configured window limit."""

    def __init__(self, account_id: str, requested: int, remaining: int) -> None:
        self.account_id = account_id
        self.requested = requested
        self.remaining = remaining
        super().__init__(
            f"quota exceeded for {account_id!r}: requested {requested}, "
            f"remaining {remaining}"
        )


class ReservationConflict(QuotaError):
    """An operation conflicts with the current reservation state."""


class ReservationExpired(QuotaError):
    """A reservation has already expired."""


class UnknownReservation(QuotaError, ValueError):
    """A reservation id is unknown or belongs to a different account."""


class UnknownWindow(QuotaError, ValueError):
    """A historical window key does not exist for the account."""


class RefundLimitExceeded(QuotaError):
    """A refund amount exceeds the not-yet-refunded remainder."""


class StorageContractError(QuotaError, TypeError):
    """An injected store returned a value outside its documented contract."""


class IdempotencyConflict(QuotaError, ValueError):
    """A duplicate request_id with conflicting parameters was detected."""
