# Quota Core

`quota_core` is a standard-library package for recording usage against a
per-account quota with fixed UTC windows. It keeps policy, timestamp math,
state transitions, storage, and presentation in separate modules.

## Current behavior

- `QuotaPolicy(limit, window_seconds)` defines a non-negative integer limit and
  a positive fixed window length. A zero limit denies every positive charge.
- `QuotaLedger.record_usage(account_id, amount)` accepts only a non-empty
  account identifier and positive integer amount. It records the full amount or
  raises `QuotaExceeded` without changing usage.
- `QuotaLedger.snapshot(account_id)` reports the current window and does not
  create a stored account just to report zero usage.
- `QuotaLedger.history(account_id)` returns only recorded windows, ordered
  chronologically. Each result is a `QuotaSnapshot` using the ledger's current
  policy limit.
- Window starts align to Unix epoch multiples in UTC. The interval includes its
  start and excludes its end. Window rollover does not carry usage forward.
- `InMemoryQuotaStore` serializes state changes by account. Separate accounts
  use separate locks. State values are immutable snapshots.

## Use

Run tests from this directory with `python3 -m unittest discover -s tests`.
Tests use only `unittest`, `datetime`, and `threading` from the standard
library. A clock and store can be injected into `QuotaLedger` to make time and
transaction outcomes deterministic.

## Main interfaces

- `QuotaPolicy(limit, window_seconds)`
- `QuotaLedger(policy, *, store=None, clock=utc_now)`
- `QuotaLedger.record_usage(account_id, amount)`
- `QuotaLedger.snapshot(account_id)`
- `QuotaStore.transact(account_id, update)` and `QuotaStore.read(account_id)`
- `fixed_window(instant, window_seconds)`
- `QuotaLedger.history(account_id)` and `history_records(snapshots)`

The store callback returns `(new_state, result)`. An exception before return
leaves the previous state published. A production adapter must preserve this
atomic transaction contract.

## Window history and reporting

Window history retains older totals instead of replacing them at rollover.
The ledger does not create a zero-use row when a caller asks for a snapshot, so
history contains windows that actually received a charge. It is intended for
small local accounting views; the in-memory store retains all recorded windows
for the process lifetime.

`snapshot_record` returns JSON-compatible fields for one window.
`history_records` preserves chronological order and rejects overlapping or
out-of-order snapshots. `format_summary` and `format_history` are compact text
views for logs and command-line consumers; callers that need durable output
should serialize `history_records` with their chosen JSON writer.

## Transaction notes

The in-memory store holds a per-account reentrant lock for the entire callback.
This makes check-and-charge atomic among threads that share that store. It is a
process-local implementation: separate processes do not coordinate, and a
restart discards state. A persistent adapter needs an account-scoped database
transaction or equivalent compare-and-swap operation. The callback must build
a new `AccountState` rather than mutating one it was given.

## Example and errors

```python
from datetime import datetime, timezone

from quota_core import QuotaLedger, QuotaPolicy
from quota_core.reporting import history_records

clock = lambda: datetime(2025, 1, 1, tzinfo=timezone.utc)
ledger = QuotaLedger(QuotaPolicy(limit=40, window_seconds=3600), clock=clock)
current = ledger.record_usage("workspace-7", 12)
rows = history_records(ledger.history("workspace-7"))
```

`current.remaining` is the available amount after the charge. A
`QuotaExceeded` exception carries `requested` and `remaining` fields so a
caller does not need to parse its message. Validation failures are domain
`ValueError` subclasses and should be handled at the request boundary.

Account identifiers are checked for non-whitespace content and otherwise
preserved byte-for-byte. Thus `"workspace"` and `" workspace "` are distinct
accounts. The library does not normalize identifiers because that can merge
accounts that an upstream system considers different.
