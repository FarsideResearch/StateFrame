from __future__ import annotations

import json

from stateframe.otel.identity import from_seed
from stateframe.otel.projection import Projector
from stateframe.otel.sources import Reader
from stateframe.otel.types import Family
from tests.otel.test_sources import KEY, SEED, _event, _journal, _write_run


def test_late_replay_reconciliation_discards_captured_provider_wait(private_root):
    digest = "a" * 64
    root = private_root / "run"
    _write_run(root)
    _journal(root, [
        _event(1, "request_submitted", request_id="cached", step=1,
               request_body_digest="sha256:" + digest),
        _event(2, "response_received", request_id="cached", step=1,
               transport_attempt_id="journal-opaque:1"),
    ])
    sends = root / "sends.jsonl"
    sends.write_text(json.dumps({"send": 1, "request_sha256": digest, "replayed": True}) + "\n",
                     encoding="utf-8")
    sends.chmod(0o600)

    reader = Reader(root, KEY, phase_spans=True)
    reconcile = reader._suppress_replayed_requests
    deferred = []
    reader._suppress_replayed_requests = lambda *args: deferred.append(args)
    try:
        occurrences, coverage = reader.poll()
    finally:
        reader.close()
    assert coverage.complete
    assert len(deferred) == 1
    assert [item.row.get("replayed") for item in occurrences if item.family is Family.JOURNAL] == [None, None]

    run, trace = from_seed(KEY, bytes.fromhex(SEED))
    projector = Projector(KEY, run, trace)
    for occurrence in occurrences:
        projector.consume(occurrence)
    for args in deferred:
        reconcile(*args)

    assert projector.finish_phases() == []
