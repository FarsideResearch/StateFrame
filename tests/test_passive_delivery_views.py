"""delivery_metric keeps per-event views instead of the whole resolved journal.

``_base_journal_events`` and ``_base_delivery_metric`` below are verbatim copies of the
5ac054f3 functions (kernel_passive_retention_delivery.py); they must never be edited. Every
case compares the shipped function with them: same metric, or the same exception type and
message. A tracemalloc check proves the peak no longer holds the resolved journal.
"""
from __future__ import annotations

import json
import os
import tracemalloc
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

import kernel_passive_retention_delivery as delivery
from kernel_measurement import externalize_journal_fields
from kernel_passive_retention import PASSIVE_HEADER, SCHEMA, snapshot_delta


# --------------------------------------------------------------------------- frozen base

def _base_journal_events(source: object) -> list[Mapping[str, object]]:
    """Read a journal path/object or accept already-decoded event records."""
    path: Path | None = None
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
    else:
        candidate = getattr(source, "path", None)
        if isinstance(candidate, (str, os.PathLike)):
            path = Path(candidate)
    if path is not None:
        from kernel_measurement import open_journal, resolve_journal_blob_refs

        events: list[Mapping[str, object]] = []
        blob_cache: dict[str, object] = {}
        with open_journal(path) as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except (TypeError, ValueError, UnicodeError) as error:
                    raise ValueError(f"invalid journal JSON at line {line_number}") from error
                if not isinstance(event, Mapping):
                    raise ValueError(f"journal event at line {line_number} is not an object")
                try:
                    resolved = resolve_journal_blob_refs(event, path, blob_cache)
                except (OSError, TypeError, ValueError) as error:
                    raise ValueError(f"invalid journal blob at line {line_number}") from error
                if not isinstance(resolved, Mapping):
                    raise ValueError(
                        f"journal event at line {line_number} did not resolve to an object"
                    )
                events.append(resolved)
        return events
    if isinstance(source, Mapping):
        return [source]
    if isinstance(source, Iterable) and not isinstance(source, (str, bytes, bytearray)):
        return [event for event in source if isinstance(event, Mapping)]
    raise TypeError("delivery metric requires a journal path, journal, or event iterable")


def _base_delivery_metric(source: object) -> dict[str, object]:
    from kernel_passive_retention import PASSIVE_HEADER

    _sequence = delivery._sequence
    _records_from_state = delivery._records_from_state
    _passive_block_text = delivery._passive_block_text
    _short_reference = delivery._short_reference
    events = _base_journal_events(source)
    stored: dict[str, dict[str, object]] = {}
    retention_state: Mapping[str, object] | None = None
    submitted: list[tuple[int, str, str]] = []
    for index, event in enumerate(events, 1):
        event_sequence = _sequence(event, index)
        if event.get("kind") == "passive_retention_state":
            state = event.get("state")
            if isinstance(state, Mapping):
                retention_state = state
            else:
                delta = event.get("state_delta")
                if isinstance(delta, Mapping):
                    from kernel_passive_retention import apply_snapshot_delta
                    retention_state = apply_snapshot_delta(retention_state, delta)
            for record in _records_from_state(retention_state):
                response_ref = record.get("response_ref")
                if not isinstance(response_ref, str) or not response_ref:
                    continue
                record_id = record.get("record_id")
                if not isinstance(record_id, str) or not record_id:
                    record_id = f"{response_ref}:{len(stored)}"
                stored.setdefault(record_id, {
                    "sequence": event_sequence,
                    "response_ref": response_ref,
                    "text": record.get("text"),
                })
        if event.get("kind") == "request_submitted":
            text = _passive_block_text(event, PASSIVE_HEADER)
            if text:
                request_id = event.get("request_id")
                submitted.append((event_sequence, str(request_id or event.get("event_id", "")), text))

    delivered: set[str] = set()
    reference_only: set[str] = set()
    provider_requests: set[str] = set()
    for record_id, record in stored.items():
        response_ref = str(record["response_ref"])
        marker = f"response={_short_reference(response_ref)}"
        for event_sequence, request_id, text in submitted:
            if event_sequence <= int(record["sequence"]) or marker not in text:
                continue
            provider_requests.add(request_id)
            body = record.get("text")
            if isinstance(body, str) and body and body in text:
                delivered.add(record_id)
            else:
                reference_only.add(record_id)
            break

    retained = len(stored)
    delivered_count = len(delivered)
    return {
        "schema": delivery.SCHEMA,
        "retained_conclusions": retained,
        "delivered_conclusions": delivered_count,
        "reference_only_conclusions": len(reference_only),
        "provider_requests_with_retention": len(provider_requests),
        "delivery_rate": (delivered_count / retained if retained else 0.0),
    }


# --------------------------------------------------------------------------- fixtures

def _state(n: int) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "work_items": [{
            "work_id": "w1", "label": "fix", "focus": "ledger", "binding": {},
            "conclusions": [{"record_id": f"r{i}", "response_ref": f"resp-{i}" + "x" * 60 * (i % 2),
                             "text": f"conclusion {i}"} for i in range(n)],
        }],
        "seen_response_refs": [f"resp-{i}" for i in range(n)],
        "omitted_count": 0,
    }


def _request(seq: int, refs: list[str], *, body: bool, padding: int = 0) -> dict[str, object]:
    block = PASSIVE_HEADER + "\n" + "\n".join(
        f"response={delivery._short_reference(ref)} " + (f"conclusion {ref.split('-')[1][:1]}" if body else "")
        for ref in refs)
    return {"kind": "request_submitted", "sequence": seq, "request_id": f"req-{seq}",
            "event_id": f"ev-{seq}",
            "payload": {"messages": [{"role": "user", "content": "task " + "y" * padding},
                                     {"role": "user", "content": "history\n" + block}]}}


def _events(turns: int = 6, *, padding: int = 0) -> list[dict[str, object]]:
    events: list[dict[str, object]] = [{"kind": "run_started", "sequence": 1}]
    previous = None
    seq = 2
    for turn in range(1, turns + 1):
        current = _state(turn)
        if turn % 2:
            events.append({"kind": "passive_retention_state", "sequence": seq, "state": current})
        else:
            events.append({"kind": "passive_retention_state", "sequence": seq,
                           "state_delta": snapshot_delta(previous, current)})
        previous = current
        seq += 1
        events.append({"kind": "noise", "sequence": seq,
                       "blob": {"rows": [{"seq": seq, "i": i, "tags": ["a", "b"]}
                                         for i in range(20 + padding)]}})
        seq += 1
        events.append(_request(seq, [f"resp-{i}" for i in range(turn)], body=turn % 3 != 0,
                               padding=padding))
        seq += 1
    events.append({"kind": "request_submitted", "request_id": None, "event_id": "no-seq",
                   "messages": [{"content": PASSIVE_HEADER + " response=resp-0"}]})
    events.append({"kind": "request_submitted", "sequence": seq + 1})
    return events


def _write_journal(path: Path, events: list[dict[str, object]], *, threshold: int = 256,
                   extra_lines: tuple[str, ...] = ()) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, int] = {}
    with path.open("w") as handle:
        for event in events:
            stored = externalize_journal_fields(event, path, cache, threshold_bytes=threshold)
            handle.write(json.dumps(stored, sort_keys=True) + "\n")
        for line in extra_lines:
            handle.write(line + "\n")
    return path


def _outcome(function, source):
    try:
        return "ok", function(source)
    except Exception as error:  # noqa: BLE001 - errors must match too
        return "error", (type(error).__name__, str(error))


def _same(source):
    shipped = _outcome(delivery.delivery_metric, source)
    base = _outcome(_base_delivery_metric, source)
    assert shipped == base
    return shipped


# --------------------------------------------------------------------------- equivalence

def test_journal_file_with_blobs_matches_base(tmp_path):
    path = _write_journal(tmp_path / "run" / "events.jsonl", _events(8))
    assert any("$blob" in line for line in path.read_text().splitlines())
    kind, metric = _same(path)
    assert kind == "ok" and metric["retained_conclusions"] > 0
    assert metric["delivered_conclusions"] > 0 and metric["reference_only_conclusions"] > 0


@pytest.mark.parametrize("extra", [
    ("{not json",),
    ("[1, 2]",),
    ('{"kind": "x", "v": {"$blob": "' + "ab" * 32 + '", "bytes": 12}}',),
])
def test_malformed_lines_raise_like_base(tmp_path, extra):
    path = _write_journal(tmp_path / "run" / "events.jsonl", _events(4), extra_lines=extra)
    kind, _ = _same(path)
    assert kind == "error"


def test_parse_errors_win_over_loop_errors_like_base(tmp_path):
    """A bad delta (raises in the loop) before a bad line: base raises the line error first."""
    events = _events(4)
    events.insert(3, {"kind": "passive_retention_state", "sequence": 3,
                      "state_delta": {"schema": "wrong"}})
    path = _write_journal(tmp_path / "run" / "events.jsonl", events, extra_lines=("{bad",))
    assert _same(path) == ("error", ("ValueError", "invalid journal JSON at line %d" % (len(events) + 1)))
    path2 = _write_journal(tmp_path / "run2" / "events.jsonl", events)
    assert _same(path2)[0] == "error"


def test_in_memory_sources_match_base():
    events = _events(5)
    _same(events)
    _same(events[1])
    _same([*events, "not a mapping", 3])
    assert _outcome(delivery.delivery_metric, iter(events)) == _outcome(_base_delivery_metric, iter(events))
    with pytest.raises(TypeError):
        delivery.delivery_metric(3)


def test_journal_object_source_matches_base(tmp_path):
    path = _write_journal(tmp_path / "run" / "events.jsonl", _events(3))

    class Journal:
        def __init__(self, p):
            self.path = p

    _same(Journal(path))
    _same(Journal(str(path)))


# --------------------------------------------------------------------------- memory

def test_peak_memory_no_longer_holds_the_resolved_journal(tmp_path):
    path = _write_journal(tmp_path / "run" / "events.jsonl", _events(30, padding=400))
    tracemalloc.start()
    try:
        _base_delivery_metric(path)
        _, base_peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        delivery.delivery_metric(path)
        _, view_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The blob cache (shared by both) still holds each resolved blob once; what goes is the
    # per-reference copy of every event, which is mostly containers.
    # The bar is 0.80 of base, not tighter: the measured ratio is allocator-dependent (0.6996 on
    # CPython 3.13.18, 0.704 on 3.14.4). A regression that holds the resolved journal again
    # lands near 1.0 and still fails clearly; the structural test below pins the cause itself.
    assert view_peak < base_peak * 0.80, (view_peak, base_peak)


def test_resolved_journal_events_are_not_retained(tmp_path, monkeypatch):
    """No resolved event outlives the read: delivery_metric keeps only its per-event views."""
    import gc
    import weakref

    import kernel_measurement

    path = _write_journal(tmp_path / "run" / "events.jsonl", _events(30, padding=400))

    class _Tracked(dict):
        __slots__ = ("__weakref__",)

    refs: list[weakref.ref] = []
    real_resolve = kernel_measurement.resolve_journal_blob_refs

    def tracking_resolve(*args, **kwargs):
        resolved = real_resolve(*args, **kwargs)
        if type(resolved) is dict:
            resolved = _Tracked(resolved)
            refs.append(weakref.ref(resolved))
        return resolved

    real_events = delivery._journal_events
    live_after_read: list[int] = []

    def checking_events(*args, **kwargs):
        rows = real_events(*args, **kwargs)
        gc.collect()
        live_after_read.append(sum(ref() is not None for ref in refs))
        return rows

    monkeypatch.setattr(kernel_measurement, "resolve_journal_blob_refs", tracking_resolve)
    monkeypatch.setattr(delivery, "_journal_events", checking_events)
    assert delivery.delivery_metric(path) == _base_delivery_metric(path)
    assert len(refs) >= 30
    # Checked while delivery_metric still holds its rows: none of them is a resolved event.
    assert live_after_read and live_after_read[0] == 0, (live_after_read, len(refs))


def _retained(seq: int, ref: str = "resp-0", text: str = "conclusion 0") -> dict[str, object]:
    return {"kind": "passive_retention_state", "sequence": seq, "state": {
        "schema": SCHEMA, "seen_response_refs": [ref], "omitted_count": 0,
        "work_items": [{"work_id": "w", "conclusions": [
            {"record_id": f"rec-{seq}", "response_ref": ref, "text": text}]}]}}


def test_top_level_messages_and_explicit_sequences_match_base():
    block = PASSIVE_HEADER + " response=resp-0 conclusion 0"
    events = [
        _retained(50),
        # later in the file but an earlier sequence: never counts as delivery
        {"kind": "request_submitted", "sequence": 10, "request_id": "early",
         "payload": {"messages": [{"content": PASSIVE_HEADER + " response=resp-0"}]}},
        # delivered only through top-level messages (no payload mapping)
        {"kind": "request_submitted", "sequence": 60, "request_id": "late",
         "messages": [{"content": block}]},
    ]
    kind, metric = _same(events)
    assert kind == "ok" and metric["delivered_conclusions"] == 1
    assert metric["reference_only_conclusions"] == 0


def test_request_identity_fallbacks_match_base():
    block = PASSIVE_HEADER + " response=resp-0"
    events = [_retained(1), _retained(2, "resp-1", "c1")]
    events += [
        {"kind": "request_submitted", "sequence": 5, "request_id": None,
         "payload": {"messages": [{"content": block}]}},
        {"kind": "request_submitted", "sequence": 6, "request_id": None, "event_id": "None",
         "payload": {"messages": [{"content": PASSIVE_HEADER + " response=resp-1"}]}},
    ]
    kind, metric = _same(events)
    assert kind == "ok" and metric["provider_requests_with_retention"] == 2
