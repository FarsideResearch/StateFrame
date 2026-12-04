# Webhook delivery service

This package is a standard-library-only model of a service that accepts events
and sends one signed HTTP request to each registered endpoint. It intentionally
uses in-memory storage and a scripted transport so the behavior is repeatable
without a network connection.

## Layout

- `webhook/types.py` owns endpoint, delivery, attempt, and state values.
- `webhook/registry.py` validates lookup and registration operations.
- `webhook/store.py` owns accepted records and endpoint-local sequence numbers.
- `webhook/service.py` validates and accepts event submissions.
- `webhook/signing.py` serializes the signed envelope and verifies HMAC values.
- `webhook/transport.py` defines a narrow request transport contract.
- `webhook/worker.py` claims one queued delivery and records its outcome.
- `tests/` exercises the public behavior using `unittest`.

## Current delivery contract

An enabled endpoint can accept a JSON object event. The service stores a copy
of the payload, assigns a unique delivery identifier and endpoint-local
sequence, and records the acceptance time. A worker chooses the oldest pending
record for an endpoint, signs the canonical JSON envelope, sends it once, and
records either a delivered or failed terminal state. A non-2xx response and a
transport exception both count as a failed attempt. The current worker has no
retry schedule or lease recovery mechanism.

To run the existing tests from this directory, use:

```sh
python3 -m unittest
```

The transport is an interface: a production adapter would implement `send`
using an HTTP client, while tests use `ScriptedTransport`. Endpoint secrets
are only read when a request is built; request bodies never include secrets.
