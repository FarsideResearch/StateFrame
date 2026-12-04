# Feature request: reliable endpoint delivery

The service currently makes one request per accepted event and treats every
non-2xx response as final. Extend its public behavior to support retries,
idempotent submissions, strict ordering within each endpoint, and dead-letter
inspection. Keep the standard-library-only and in-memory test setup usable.

## Public interfaces

Extend `DeliveryService.enqueue(endpoint_id, event_type, payload,
idempotency_key=None)`. A successful call returns a `Delivery`. Add
`IdempotencyConflict` as a `DeliveryError` subclass for reuse of a key with a
different event. An invalid idempotency key, event type or payload raises
`InvalidDelivery`, and an unknown endpoint raises `EndpointNotFound`. `Delivery` exposes `idempotency_key`, `next_attempt_at`,
`lease_until`, and `dead_letter_reason` fields. `idempotency_key` is `None`
when no key was supplied; `next_attempt_at` is non-`None` only in
`retry_wait`; `lease_until` is non-`None` only in `in_flight`; and
`dead_letter_reason` is non-`None` only in `dead_letter`. `DeliveryState`
contains exactly `pending`, `in_flight`, `retry_wait`, `delivered`, and
`dead_letter`.

Extend `DeliveryWorker(registry, store, transport, clock=time.time,
max_attempts=5, base_delay_seconds=1, max_delay_seconds=60, lease_seconds=30)`
and keep
`run_one(endpoint_id, worker_id="worker-1", now=None)`. `now`, when supplied,
is the instant used to decide eligibility and to stamp that request attempt;
otherwise the injected clock is read once and that value is used. Add
`InMemoryDeliveryStore.list_dead_letters(endpoint_id=None)` returning detached
`Delivery` values ordered by endpoint id and acceptance sequence.

Export `IdempotencyConflict` and `InjectedCrash` from `webhook`. The store's
`inject_crash(boundary, commit_number=1)` is the deterministic crash seam.
`boundary` is `before_commit` or `after_commit`; `commit_number` counts
successive store transactions that reach a commit boundary after arming,
starting at 1. Each atomic insert, claim, or outcome update is one transaction.
The injection is one-shot. The selected transaction raises `InjectedCrash`.
A pre-commit crash persists none of that transaction's
changes. A post-commit crash persists all of them before raising. The same
store object represents durable storage across worker reconstruction. Tests
may inject a clock or a barrier-controlled store or transport; no behavior
depends on sleeping or network access.

## Requirements

1. A call to `enqueue` without an idempotency key creates a new delivery every
   time. A supplied key must be a string containing at least one non-whitespace
   character. The key is compared exactly as supplied, including case and
   surrounding whitespace.
2. Idempotency keys are unique within one endpoint. Repeating the same key
   with the same event type and JSON payload returns the original delivery,
   with its original id, sequence, acceptance time, and state. Event type and
   string contents are compared exactly; JSON object key order is ignored,
   array order is significant, and JSON value types are distinct (`1` differs
   from `1.0`). Reusing that key with a different event type or payload raises
   `IdempotencyConflict` and changes no stored record.
3. Event type must be a nonblank string and payload must be a finite JSON
   object. Idempotency is checked only after endpoint existence, endpoint
   enabled state, event type, and JSON payload validity have been validated. A
   repeat must not allocate another endpoint sequence or create another
   delivery.
4. The existing endpoint-local sequence remains monotonic in acceptance
   order. A delivery is eligible only when every lower-sequence delivery for
   that endpoint is either `delivered` or `dead_letter`. A `pending`,
   `retry_wait`, or `in_flight` delivery blocks all later deliveries for that
   endpoint, even if a later item would otherwise be due.
5. Endpoints are independent. A blocked delivery for one endpoint does not
   prevent a worker from processing the head delivery of another endpoint.
6. Any 2xx response changes the delivery to `delivered`. A non-2xx response
   or transport exception is a failed attempt. Durably recorded attempt
   numbers start at 1 and increase by exactly one. If a request reaches the
   transport but the process crashes before its outcome commits, that
   uncommitted request is absent from attempt history and may be sent again
   with the same delivery id and next uncommitted attempt number. Every
   request includes that id in `X-Delivery-Id` and signs the existing
   canonical body as the baseline worker does.
7. `max_attempts` is a positive integer and counts the initial request. After
   a failed attempt numbered `n`, if `n < max_attempts`, the state becomes
   `retry_wait` and `next_attempt_at` is the failure instant plus
   `min(base_delay_seconds * 2 ** (n - 1), max_delay_seconds)`. Both delay
   settings must be positive finite integers or floats, excluding booleans.
   The failure instant is the observation instant used for that attempt. No
   request is sent before `next_attempt_at`; at the exact instant the head
   delivery is eligible.
8. A failure on attempt `max_attempts` changes the state to `dead_letter`.
   The final attempt, status or transport error, and a non-empty
   `dead_letter_reason` remain inspectable. For an HTTP failure the reason is
   `HTTP <status_code>`; for a transport exception it is the exception type
   and message recorded by that attempt. A dead-lettered item is terminal for
   ordering and is returned by `list_dead_letters`; successful deliveries and
   retry-wait deliveries are not.
9. A worker call that finds no eligible head delivery returns `None` and does
   not send a request. Otherwise it returns the latest detached delivery
   value. Attempt timestamps use the one observation instant described above.
   On success or dead-lettering, both `next_attempt_at` and `lease_until` are
   cleared.
10. Concurrent workers cannot send the same delivery concurrently while its
    lease is valid. When one worker has claimed the endpoint head and is held
    inside `Transport.send`, a second worker call observed before the lease
    expiry returns `None`; it does not claim a later item. A barrier in the
    test transport must be sufficient to assert this without sleeps.
11. A claim is valid for `lease_seconds` from its observation instant. A
    second worker cannot claim it before `lease_until`; at the exact expiry it
    can be claimed again if the prior worker did not persist an attempt
    outcome. Expiring a claim does not increment the attempt count. Each claim
    has a unique identity even when `worker_id` is reused. Once a claim is
    replaced, a late completion from its previous owner is ignored and cannot
    change state or append an attempt; that call returns the current stored
    delivery. `lease_until` is the observation instant plus `lease_seconds`.
12. A `before_commit` crash while a submission is being stored leaves no
    record or idempotency reservation. An `after_commit` crash may cause the
    caller to retry the same submission; that retry returns the committed
    delivery and does not consume a second sequence number.
13. A `before_commit` crash during a claim leaves the pre-claim state and
    attempt history unchanged and sends no request. An `after_commit` crash
    during a claim leaves the delivery in `in_flight` until lease expiry, with
    no request sent and no attempt added. A `before_commit` crash while
    recording a request outcome leaves the claim recoverable and the attempt
    count unchanged from its value before that outcome transaction. An
    `after_commit` crash leaves the complete outcome, next-attempt time, and
    state visible together. Reconstructing a worker with the same store must
    not skip the endpoint head or count one durable outcome twice. A request
    may be repeated after a crash before its outcome commits, but it keeps the
    same delivery id.
14. Invalid worker configuration is rejected before any record is claimed:
    `max_attempts` must be a positive integer, delays and lease duration must
    be positive finite integers or floats, and booleans are not accepted as
    integers or durations. `worker_id` must be a nonblank string. An explicit
    `now` and a value returned by `clock` must be finite integers or floats;
    booleans are invalid.
15. Existing signing, endpoint validation, payload detachment, and
    `python3 -m unittest` behavior remain compatible with the existing suite.

Three existing tests in `repo/tests/test_delivery.py` describe the one-attempt
behavior this feature replaces: `test_non_success_status_is_a_terminal_failure`,
`test_transport_exception_is_recorded_without_leaking_exception_object` and
`test_claim_can_reserve_next_pending_record_while_another_is_in_flight`. Update or
remove them. All other existing tests must keep passing.
