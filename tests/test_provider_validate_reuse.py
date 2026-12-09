"""Provider-span overhead: repeated final-wire checks of one unchanged send run once.

Every main send validated the same sealed request four times (provider entry, transport
prologue, pre-send guard, post-submission guard) and parsed the same wire for string hygiene
more than once. These tests pin the call counts, the fail-closed behavior, and byte parity.
"""
from __future__ import annotations

import hashlib
import json
import time
from types import SimpleNamespace

import kernel_provider_validate_reuse as reuse
import kernel_wire_string_hygiene as hygiene
import pytest
from kernel_request_seal import QualifiedRequest, RequestSealError


class Journal:
    def __init__(self):
        self.events: list[dict] = []
        self.sequence = 10
        self.generation = 3

    def emit(self, kind, **fields):
        self.events.append({"kind": kind, **fields})
        self.sequence += 1
        return {"event_id": f"e{self.sequence}"}

    def receipt_cursor(self):
        return SimpleNamespace(sequence=self.sequence, generation=self.generation)


def _wire(extra=""):
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi" + extra}]}).encode()


def _seal(wire=None, request_id="req-1"):
    wire = wire if wire is not None else _wire()
    seal = object.__new__(QualifiedRequest)
    object.__setattr__(seal, "request_id", request_id)
    object.__setattr__(seal, "wire", wire)
    object.__setattr__(seal, "body_digest", hashlib.sha256(wire).hexdigest())
    object.__setattr__(seal, "deadline", None)
    return seal


def _fixture(monkeypatch, mode, result=None):
    monkeypatch.setenv(reuse.SWITCH, mode)
    journal = Journal()
    runtime = SimpleNamespace(journal=journal, current_request_id="req-1")
    capture = SimpleNamespace(journal=journal, request_id="req-1")
    calls = {"full": 0}

    def full():
        calls["full"] += 1
        if isinstance(result, BaseException):
            raise result

    return capture, runtime, journal, calls, full


def _run(seal, capture, runtime, body, full):
    reuse.validate_with_reuse(seal, capture, runtime, body, full)


def test_mode_default_is_shadow_and_unknown_is_off(monkeypatch):
    monkeypatch.delenv(reuse.SWITCH, raising=False)
    assert reuse.mode() == "shadow"
    monkeypatch.setenv(reuse.SWITCH, "bogus")
    assert reuse.mode() == "off"
    for value in ("off", "shadow", "on"):
        monkeypatch.setenv(reuse.SWITCH, value)
        assert reuse.mode() == value


def test_off_always_runs_full_validation(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "off")
    seal, body = _seal(), json.loads(_wire())
    for _ in range(4):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 4


def test_on_runs_full_validation_once_for_an_unchanged_send(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on")
    seal, body = _seal(), json.loads(_wire())
    for _ in range(4):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 1
    assert capture._provider_validate_reuse_stats["reused"] == 3


def test_on_revalidates_after_a_receipt_is_written(monkeypatch):
    capture, runtime, journal, calls, full = _fixture(monkeypatch, "on")
    seal, body = _seal(), json.loads(_wire())
    _run(seal, capture, runtime, body, full)
    journal.generation += 1
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 2


def test_audit_only_journal_records_do_not_force_revalidation(monkeypatch):
    capture, runtime, journal, calls, full = _fixture(monkeypatch, "on")
    seal, body = _seal(), json.loads(_wire())
    _run(seal, capture, runtime, body, full)
    journal.emit("provider_boundary_contract_asserted")
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 1


def test_on_revalidates_after_receipts_or_authority_objects_change(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on")
    seal, body = _seal(), json.loads(_wire())
    runtime.test_receipts = []
    _run(seal, capture, runtime, body, full)
    runtime.test_receipts.append("green")
    _run(seal, capture, runtime, body, full)
    capture.request_action_contract = {"replaced": True}
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 3


def test_on_revalidates_a_mutated_body_and_fails_closed(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on")
    seal, body = _seal(), json.loads(_wire())

    def strict_full():
        full()
        if json.dumps(body).encode() != seal.wire:
            raise RequestSealError("qualified request body changed after seal")

    _run(seal, capture, runtime, body, strict_full)
    body["messages"][0]["content"] = "changed"
    with pytest.raises(RequestSealError):
        _run(seal, capture, runtime, body, strict_full)
    assert calls["full"] == 2


def test_on_never_reuses_across_requests_or_captures(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on")
    body = json.loads(_wire())
    _run(_seal(), capture, runtime, body, full)
    _run(_seal(request_id="req-2"), capture, runtime, body, full)
    other = SimpleNamespace(journal=runtime.journal, request_id="req-1")
    _run(_seal(), other, runtime, body, full)
    assert calls["full"] == 3


def test_a_failed_validation_is_never_remembered(monkeypatch):
    error = RequestSealError("authority changed")
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on", result=error)
    seal, body = _seal(), json.loads(_wire())
    for _ in range(2):
        with pytest.raises(RequestSealError):
            _run(seal, capture, runtime, body, full)
    assert calls["full"] == 2


def test_on_still_enforces_the_request_deadline(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on")
    seal, body = _seal(), json.loads(_wire())

    def deadline_aware_full():
        full()
        if seal.deadline is not None and time.monotonic() >= seal.deadline:
            raise TimeoutError("qualified request deadline expired")

    _run(seal, capture, runtime, body, deadline_aware_full)
    object.__setattr__(seal, "deadline", 0.0)
    with pytest.raises(TimeoutError):
        _run(seal, capture, runtime, body, deadline_aware_full)
    assert calls["full"] == 2


def test_shadow_computes_fresh_every_time_and_counts_agreement(monkeypatch):
    capture, runtime, journal, calls, full = _fixture(monkeypatch, "shadow")
    seal, body = _seal(), json.loads(_wire())
    for _ in range(4):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 4
    assert capture._provider_validate_reuse_stats["shadow_agree"] == 3
    assert not journal.events


def test_shadow_journals_a_mismatch_and_uses_the_fresh_failure(monkeypatch):
    capture, runtime, journal, calls, _ = _fixture(monkeypatch, "shadow")
    seal, body = _seal(), json.loads(_wire())
    outcomes = [None, RequestSealError("runtime authority changed")]

    def full():
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    _run(seal, capture, runtime, body, full)
    with pytest.raises(RequestSealError):
        _run(seal, capture, runtime, body, full)
    assert [event["kind"] for event in journal.events] == ["provider_validate_reuse_shadow_mismatch"]
    assert journal.events[0]["error_type"] == "RequestSealError"
    assert capture._provider_validate_reuse_stats["shadow_mismatch"] == 1


def test_key_failure_falls_back_to_full_validation(monkeypatch):
    capture, runtime, _, calls, full = _fixture(monkeypatch, "on")
    runtime.journal = SimpleNamespace()  # no receipt_cursor
    capture.journal = runtime.journal
    seal, body = _seal(), json.loads(_wire())
    for _ in range(3):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 3


def test_qualified_request_validate_routes_through_reuse(monkeypatch):
    capture, runtime, _, calls, _ = _fixture(monkeypatch, "on")
    seen = []
    monkeypatch.setattr(QualifiedRequest, "_validate_full",
                        lambda self, c, r, b=None: seen.append(1), raising=False)
    seal, body = _seal(), json.loads(_wire())
    for _ in range(4):
        QualifiedRequest.validate(seal, capture, runtime, body)
    assert len(seen) == 1


def test_wire_string_hygiene_parses_one_wire_once(monkeypatch):
    wire = _wire(" repeated")
    count = {"parse": 0}
    real = json.loads

    def counting(data, *args, **kwargs):
        count["parse"] += 1
        return real(data, *args, **kwargs)

    monkeypatch.setattr(hygiene.json, "loads", counting)
    hygiene._reset_memo()
    results = [hygiene.first_wire_string_violation(wire) for _ in range(5)]
    assert count["parse"] == 1
    assert all(result is None for result in results)


def test_wire_string_hygiene_memo_keeps_violations_and_never_crosses_wires():
    clean, dirty = _wire(), json.dumps({"messages": [{"content": "a\u0000b"}]}).encode()
    hygiene._reset_memo()
    first = hygiene.first_wire_string_violation(dirty)
    assert first is not None and first.kind
    assert hygiene.first_wire_string_violation(dirty) == first
    assert hygiene.first_wire_string_violation(clean) is None
    assert hygiene.first_wire_string_violation(dirty) == first
    assert hygiene.first_wire_string_violation(b"{not json") is not None


def test_wire_string_hygiene_memo_matches_unmemoized_result_on_equal_bytes():
    dirty = json.dumps({"messages": [{"content": "ok"}, {"content": "x\ud800y"}]}).encode(
        "utf-8", "surrogatepass")
    hygiene._reset_memo()
    assert hygiene.first_wire_string_violation(dirty) == hygiene.first_wire_string_violation(bytes(dirty))
    assert hygiene.first_wire_string_violation(dirty) == hygiene._first_wire_string_violation_uncached(dirty)
