"""Quota ledger orchestration for direct, atomic usage recording."""

from __future__ import annotations

from .clock import Clock, read_utc, utc_now
from .errors import InvalidAccount, InvalidAmount, QuotaExceeded
from .models import AccountState, QuotaSnapshot
from .policy import QuotaPolicy
from .store import InMemoryQuotaStore, QuotaStore
from .windows import WindowBounds, bounds_from_key, fixed_window


class QuotaLedger:
    """Record usage against one policy with injected time and storage.

    Instances can share a :class:`QuotaStore` to coordinate updates across
    threads. A charge either fits in full or leaves the stored state unchanged.
    """

    def __init__(
        self,
        policy: QuotaPolicy,
        *,
        store: QuotaStore | None = None,
        clock: Clock = utc_now,
    ) -> None:
        if not isinstance(policy, QuotaPolicy):
            raise TypeError("policy must be a QuotaPolicy")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.policy = policy
        self.store = store if store is not None else InMemoryQuotaStore()
        if not callable(getattr(self.store, "transact", None)):
            raise TypeError("store must provide transact(account_id, update)")
        if not callable(getattr(self.store, "read", None)):
            raise TypeError("store must provide read(account_id)")
        self.clock = clock

    def record_usage(self, account_id: str, amount: int) -> QuotaSnapshot:
        """Charge a positive integer amount in the current window atomically."""

        _validate_account(account_id)
        _validate_amount(amount)
        bounds = self._current_window()

        def apply(state: AccountState) -> tuple[AccountState, QuotaSnapshot]:
            used = state.usage_for(bounds.key)
            remaining = max(0, self.policy.limit - used)
            if amount > remaining:
                raise QuotaExceeded(account_id, amount, remaining)
            new_state = state.with_usage(bounds.key, used + amount)
            return new_state, self._snapshot(account_id, bounds, used + amount)

        return self.store.transact(account_id, apply)

    def snapshot(self, account_id: str) -> QuotaSnapshot:
        """Read current usage without creating a stored zero-usage window."""

        _validate_account(account_id)
        bounds = self._current_window()
        state = self.store.read(account_id)
        return self._snapshot(account_id, bounds, state.usage_for(bounds.key))

    def history(self, account_id: str) -> tuple[QuotaSnapshot, ...]:
        """Return stored windows with non-zero charges in chronological order."""

        _validate_account(account_id)
        state = self.store.read(account_id)
        snapshots = []
        for usage in state.ordered_windows():
            bounds = bounds_from_key(usage.window_key, self.policy.window_seconds)
            snapshots.append(self._snapshot(account_id, bounds, usage.used))
        return tuple(snapshots)

    def _current_window(self) -> WindowBounds:
        now = read_utc(self.clock)
        return fixed_window(now, self.policy.window_seconds)

    def _snapshot(
        self, account_id: str, bounds: WindowBounds, used: int
    ) -> QuotaSnapshot:
        return QuotaSnapshot(
            account_id=account_id,
            window_key=bounds.key,
            window_start=bounds.start,
            window_end=bounds.end,
            limit=self.policy.limit,
            used=used,
        )


def _validate_account(account_id: str) -> None:
    if not isinstance(account_id, str) or not account_id.strip():
        raise InvalidAccount("account_id must be a non-empty string")


def _validate_amount(amount: int) -> None:
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise InvalidAmount("amount must be a positive integer")
