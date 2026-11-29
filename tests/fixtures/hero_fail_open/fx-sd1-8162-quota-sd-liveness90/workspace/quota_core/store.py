"""Atomic per-account in-memory storage used by the ledger and test doubles."""

from __future__ import annotations

from threading import RLock
from typing import Callable, Protocol, TypeVar

from .errors import InvalidAccount, StorageContractError
from .models import AccountState

T = TypeVar("T")
Update = Callable[[AccountState], tuple[AccountState, T]]


class QuotaStore(Protocol):
    """Storage API required by :class:`QuotaLedger`.

    ``transact`` must serialize updates for one account and publish either the
    old state or the returned new state. Different accounts may progress
    independently. The callback must not mutate its input state.
    """

    def transact(self, account_id: str, update: Update[T]) -> T:
        """Atomically update one account and return the callback result."""

    def read(self, account_id: str) -> AccountState:
        """Return an immutable snapshot for one account."""


class InMemoryQuotaStore:
    """Thread-safe process-local store with one lock per account."""

    def __init__(self) -> None:
        self._registry_lock = RLock()
        self._states: dict[str, AccountState] = {}
        self._locks: dict[str, RLock] = {}

    def _lock_for(self, account_id: str) -> RLock:
        with self._registry_lock:
            lock = self._locks.get(account_id)
            if lock is None:
                lock = RLock()
                self._locks[account_id] = lock
            return lock

    def transact(self, account_id: str, update: Update[T]) -> T:
        """Run the update under an account lock and commit only on success."""

        _validate_account(account_id)
        if not callable(update):
            raise TypeError("update must be callable")
        lock = self._lock_for(account_id)
        with lock:
            current = self._states.get(account_id, AccountState())
            candidate, result = update(current)
            if not isinstance(candidate, AccountState):
                raise StorageContractError("update must return AccountState")
            self._states[account_id] = candidate
            return result

    def read(self, account_id: str) -> AccountState:
        """Return the immutable state currently committed for an account."""

        _validate_account(account_id)
        lock = self._lock_for(account_id)
        with lock:
            return self._states.get(account_id, AccountState())

    def account_count(self) -> int:
        """Return the number of accounts with a committed state."""

        with self._registry_lock:
            return len(self._states)


def _validate_account(account_id: str) -> None:
    if not isinstance(account_id, str) or not account_id.strip():
        raise InvalidAccount("account_id must be a non-empty string")
