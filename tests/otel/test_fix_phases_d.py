from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
import os
from types import SimpleNamespace

from stateframe.otel import authority, companion, store as store_module
from stateframe.otel.identity import derive, from_seed
from stateframe.otel.projection import Projector
from stateframe.otel.sources import Reader
from stateframe.otel.store import Store
from stateframe.otel.types import (
    Coverage,
    Cursor,
    ExportResult,
    Family,
    Namespace,
    Reason,
    ResultKind,
    SourceOccurrence,
)
from tests.otel.support import synthetic_batch
from tests.otel.test_sources import KEY, SEED, _event, _write_json, _write_run


def test_plain_check_receipt_counts_one_missing_check_boundary_per_execution(private_root):
    root = private_root / "run"
    _write_run(root)
    journal = root / "worker/plain/events.jsonl"
    journal.parent.mkdir(mode=0o700, parents=True)
    rows = [
        _event(1, request=1),
        _event(2, "response", request=1),
        _event(3, "check_receipt", execution_id="check-once", status="PASS"),
        _event(4, "check_receipt", execution_id="check-once", status="PASS"),
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    journal.chmod(0o600)

    run_ref, trace_id = from_seed(KEY, bytes.fromhex(SEED))
    reader = Reader(root, KEY, phase_spans=True)
    try:
        occurrences, coverage = reader.poll()
    finally:
        reader.close()
    assert coverage == Coverage(True, ())
    projector = Projector(KEY, run_ref, trace_id)
    for occurrence in occurrences:
        projector.consume(occurrence)
    for space in dict.fromkeys(occurrence.space for occurrence in occurrences):
        projector.seal(space, coverage)
    phases = projector.finish_phases()

    assert [span.name for span in phases] == ["stateframe.phase.request_wait", "stateframe.phase.coverage"]
    attrs = {attr.key: attr.value for attr in phases[-1].attrs}
    assert attrs["stateframe.phase.missing_count"] == 1


def test_phase_only_partial_is_ignored_by_a_later_phase_opt_out_export(monkeypatch, private_root):
    run = private_root / "run"
    _write_run(run)
    spec = {"schema": "stateframe-run/1", "run_identity_seed": SEED}
    summary = {"runtime_outcome": "completed", "check_outcome": "pass"}
    _write_json(run / "summary.json", summary, root=run)
    state_root = private_root / "state"
    state_root.mkdir(mode=0o700)
    home = private_root / "home"
    home.mkdir(mode=0o700)
    seed = bytes.fromhex(SEED)
    run_ref, trace_id = from_seed(KEY, seed)
    base = synthetic_batch().spans[0]
    ordinary = replace(base, trace_id=trace_id,
                       span_id=derive(KEY, "phase-fix-ordinary", (seed,), 8))
    phase = replace(base, name="stateframe.phase.request_wait", trace_id=trace_id,
                    span_id=derive(KEY, "phase-fix-phase", (seed,), 8))
    space = Namespace(run_ref, 1, None, None)
    occurrence = SourceOccurrence(
        space, Family.SPEC, 1, 1_730_000_000_000_000_000, {},
        Cursor(b"s" * 16, b"g" * 32, 0, 1, None),
    )

    class FakeReader:
        def __init__(self, *_args, **_kwargs):
            pass

        def poll(self):
            return [occurrence], Coverage(True, ())

        def close(self):
            pass

    class FakeProjector:
        def __init__(self, *_args, **_kwargs):
            self.coverage = Coverage(True, ())

        def consume(self, _occurrence):
            return (SimpleNamespace(spans=(ordinary,)),)

        def seal(self, _space, _coverage):
            return ()

        def finish_phases(self):
            return [phase]

    monkeypatch.setattr(companion, "protect_process", lambda **_kwargs: None)
    monkeypatch.setattr(companion, "policy_view", lambda _root: SimpleNamespace(
        seed=seed, attempt=1, profile="restricted", environment={}, grants=(),
        authority_records=(), source_generation=None,
    ))
    monkeypatch.setattr(companion, "_run_lock_held", lambda *_args: False)
    monkeypatch.setattr(companion, "admit", lambda *_args: Coverage(True, ()))
    monkeypatch.setattr(companion, "config_path_allowed", lambda *_args: True)
    monkeypatch.setattr(companion, "transport_paths_allowed", lambda *_args: True)
    monkeypatch.setattr(companion, "safe_home", lambda: home)
    monkeypatch.setattr(companion, "_state_root", lambda **_kwargs: state_root)
    monkeypatch.setattr(companion, "_identity_key", lambda *_args, **_kwargs: KEY)
    monkeypatch.setattr(companion, "Reader", FakeReader)
    monkeypatch.setattr(companion, "Projector", FakeProjector)
    monkeypatch.setattr(authority, "_read_record", lambda record: spec if record.name == "spec.json" else summary)
    monkeypatch.setattr(store_module, "_BATCH_ITEMS", 1)
    sent = []

    def send(batch, *_args):
        names = tuple(span.name for span in batch.spans)
        sent.append(names)
        if all(name.startswith("stateframe.phase.") for name in names):
            return ExportResult(ResultKind.PARTIAL, 0, len(names), Reason.PARTIAL_REJECTION, None, False)
        return ExportResult(ResultKind.ACCEPTED, len(names), 0, None, None, False)

    monkeypatch.setattr(companion, "_send", send)
    for name in tuple(os.environ):
        if name.startswith("OTEL_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "otlp")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/json")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:4318/v1/traces")
    monkeypatch.setenv("OTEL_STATEFRAME_PHASE_SPANS", "true")

    assert companion.export(run, trust_source=True) == 1
    assert sent == [("stateframe.invocation",), ("stateframe.phase.request_wait",)]

    monkeypatch.setenv("OTEL_STATEFRAME_PHASE_SPANS", "false")
    assert companion.export(run, trust_source=True) == 0
    assert sent == [("stateframe.invocation",), ("stateframe.phase.request_wait",)]

    with closing(Store(state_root, KEY, read_only=True)) as store:
        assert store.partial(next(iter(store.destinations(trace_id))), trace_id, include_phases=True)
        assert not store.partial(next(iter(store.destinations(trace_id))), trace_id, include_phases=False)
