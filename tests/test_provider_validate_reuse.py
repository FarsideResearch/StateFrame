"""Provider-span overhead: repeated final-wire checks of one unchanged send run once, audit intact.

A main send validates its sealed request at several boundaries. A pass that succeeded is reused
while nothing it depends on moved, and every reuse journals a compact record that points at the
original assertion, so an auditor can prove each boundary was checked on every send.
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

CONTRACT = "sha256:contract-1"


class Journal:
    def __init__(self):
        self.events: list[dict] = []

    def emit(self, kind, **fields):
        record = {"kind": kind, "sequence": len(self.events) + 1, **fields}
        self.events.append(record)
        return record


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


def _fixture(*, asserts=True, result=None):
    journal = Journal()
    runtime = SimpleNamespace(journal=journal, current_request_id="req-1")
    capture = SimpleNamespace(journal=journal, request_id="req-1")
    calls = {"full": 0}

    def full():
        """Stand in for a validation: it asserts the boundary contract like the real one."""
        calls["full"] += 1
        if isinstance(result, BaseException):
            raise result
        if asserts:
            record = journal.emit("provider_boundary_contract_asserted", request_id="req-1",
                                  boundary=reuse.QUALIFIED_BOUNDARY, decision_digest=CONTRACT)
            runtime._completion_owner_last_boundary_assertion = {
                "request_id": "req-1", "boundary": reuse.QUALIFIED_BOUNDARY,
                "decision_digest": CONTRACT, "sequence": record["sequence"]}

    return capture, runtime, journal, calls, full


def _run(seal, capture, runtime, body, full):
    reuse.validate_with_reuse(seal, capture, runtime, body, full)


def test_validation_runs_once_for_an_unchanged_send():
    capture, runtime, _, calls, full = _fixture()
    seal, body = _seal(), json.loads(_wire())
    for _ in range(7):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 1
    assert capture._provider_validate_reuse_stats["reused"] == 6


def test_every_reuse_journals_a_record_pointing_at_the_assertion():
    capture, runtime, journal, _, full = _fixture()
    seal, body = _seal(), json.loads(_wire())
    for _ in range(3):
        _run(seal, capture, runtime, body, full)
    asserted = [e for e in journal.events if e["kind"] == "provider_boundary_contract_asserted"]
    reused = [e for e in journal.events if e["kind"] == reuse.REUSED_KIND]
    assert len(asserted) == 1 and len(reused) == 2
    for record in reused:
        assert record["request_id"] == "req-1"
        assert record["contract_id"] == CONTRACT
        assert record["request_sha256"] == "sha256:" + seal.body_digest
        assert record["asserted_sequence"] == asserted[0]["sequence"]


def test_no_original_assertion_means_no_reuse():
    capture, runtime, journal, calls, full = _fixture(asserts=False)
    seal, body = _seal(), json.loads(_wire())
    for _ in range(3):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 3
    assert not [e for e in journal.events if e["kind"] == reuse.REUSED_KIND]


def test_an_assertion_for_another_request_is_not_cited():
    capture, runtime, journal, calls, full = _fixture(asserts=False)
    runtime._completion_owner_last_boundary_assertion = {
        "request_id": "req-0", "boundary": reuse.QUALIFIED_BOUNDARY,
        "decision_digest": CONTRACT, "sequence": 1}
    seal, body = _seal(), json.loads(_wire())
    for _ in range(2):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 2
    assert not [e for e in journal.events if e["kind"] == reuse.REUSED_KIND]


def test_a_reuse_record_that_cannot_be_written_validates_in_full():
    capture, runtime, journal, calls, full = _fixture()
    seal, body = _seal(), json.loads(_wire())
    _run(seal, capture, runtime, body, full)

    def broken(kind, **fields):
        if kind == reuse.REUSED_KIND:
            raise OSError("journal unavailable")
        return Journal.emit(journal, kind, **fields)

    journal.emit = broken
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 2


def test_receipts_or_replaced_authority_objects_force_revalidation():
    capture, runtime, _, calls, full = _fixture()
    seal, body = _seal(), json.loads(_wire())
    runtime.test_receipts = []
    _run(seal, capture, runtime, body, full)
    runtime.test_receipts.append("green")
    _run(seal, capture, runtime, body, full)
    capture.request_action_contract = {"replaced": True}
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 3


def test_audit_only_journal_records_do_not_force_revalidation():
    capture, runtime, journal, calls, full = _fixture()
    seal, body = _seal(), json.loads(_wire())
    _run(seal, capture, runtime, body, full)
    journal.emit("provider_boundary_contract_asserted", request_id="req-1", boundary="wire")
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 1


def test_a_mutated_body_fails_closed():
    capture, runtime, _, calls, full = _fixture()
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


def test_never_reuses_across_requests_or_captures():
    capture, runtime, _, calls, full = _fixture()
    body = json.loads(_wire())
    _run(_seal(), capture, runtime, body, full)
    _run(_seal(request_id="req-2"), capture, runtime, body, full)
    other = SimpleNamespace(journal=runtime.journal, request_id="req-1")
    _run(_seal(), other, runtime, body, full)
    assert calls["full"] == 3


def test_a_failed_validation_is_never_remembered():
    capture, runtime, _, calls, full = _fixture(result=RequestSealError("authority changed"))
    seal, body = _seal(), json.loads(_wire())
    for _ in range(2):
        with pytest.raises(RequestSealError):
            _run(seal, capture, runtime, body, full)
    assert calls["full"] == 2


def test_a_failure_after_a_pass_forgets_the_pass():
    capture, runtime, _, calls, _ = _fixture()
    seal, body = _seal(), json.loads(_wire())
    outcomes = [None, RequestSealError("authority changed"), None]

    def full():
        calls["full"] += 1
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    _run(seal, capture, runtime, body, full)
    capture._provider_validate_reuse_pass = None
    with pytest.raises(RequestSealError):
        _run(seal, capture, runtime, body, full)
    _run(seal, capture, runtime, body, full)
    assert calls["full"] == 3


def test_the_deadline_is_still_enforced_on_reuse():
    capture, runtime, _, calls, full = _fixture()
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


def test_key_failure_falls_back_to_full_validation():
    capture, runtime, _, calls, full = _fixture()
    seal = SimpleNamespace(request_id="req-1", wire=_wire(), deadline=None)  # no body_digest: no usable key
    body = json.loads(_wire())
    for _ in range(3):
        _run(seal, capture, runtime, body, full)
    assert calls["full"] == 3


def test_qualified_request_validate_routes_through_reuse(monkeypatch):
    capture, runtime, _, _, _ = _fixture()
    seen = []
    monkeypatch.setattr(QualifiedRequest, "_validate_full",
                        lambda self, c, r, b=None: seen.append(1), raising=False)
    seal, body = _seal(), json.loads(_wire())
    for _ in range(4):
        QualifiedRequest.validate(seal, capture, runtime, body)
    assert len(seen) == 4  # no original assertion was recorded, so nothing is skipped


def test_the_switch_and_the_shadow_kind_are_gone():
    assert not hasattr(reuse, "SWITCH") and not hasattr(reuse, "mode")
    source = open(reuse.__file__).read()
    assert "shadow_mismatch" not in source and "STATEFRAME_PROVIDER_VALIDATE_REUSE" not in source


# --- audit coverage -------------------------------------------------------------------------

def audit_gaps(events):
    """Return every boundary assertion or reuse record that does not prove a check of its send.

    Each reuse record must name an existing assertion with the same request, boundary and
    contract, and carry the sha of the request that was actually submitted.
    """
    by_sequence = {e["sequence"]: e for e in events}
    submitted = {e["request_id"]: e["request_body_digest"]
                 for e in events if e["kind"] == "request_submitted"}
    gaps = []
    for event in events:
        if event["kind"] != reuse.REUSED_KIND:
            continue
        original = by_sequence.get(event.get("asserted_sequence"))
        if original is None or original["kind"] != "provider_boundary_contract_asserted":
            gaps.append(("dangling", event["sequence"]))
        elif (original["request_id"], original["boundary"], original["decision_digest"]) != (
                event["request_id"], event["boundary"], event["contract_id"]):
            gaps.append(("mismatch", event["sequence"]))
        elif event["asserted_sequence"] >= event["sequence"]:
            gaps.append(("forward_reference", event["sequence"]))
        if submitted.get(event["request_id"]) not in (None, event["request_sha256"]):
            gaps.append(("sha_differs_from_submission", event["sequence"]))
    return gaps


def test_a_journal_of_sends_is_fully_covered():
    journal = Journal()
    for number in range(1, 4):
        request_id = f"req-{number}"
        wire = _wire(str(number))
        seal = _seal(wire, request_id=request_id)
        runtime = SimpleNamespace(journal=journal)
        capture = SimpleNamespace(journal=journal, request_id=request_id)

        def full(request_id=request_id, runtime=runtime):
            record = journal.emit("provider_boundary_contract_asserted", request_id=request_id,
                                  boundary=reuse.QUALIFIED_BOUNDARY, decision_digest=f"d-{request_id}")
            runtime._completion_owner_last_boundary_assertion = {
                "request_id": request_id, "boundary": reuse.QUALIFIED_BOUNDARY,
                "decision_digest": f"d-{request_id}", "sequence": record["sequence"]}

        for _ in range(7):
            _run(seal, capture, runtime, json.loads(wire), full)
        journal.emit("request_submitted", request_id=request_id,
                     request_body_digest="sha256:" + seal.body_digest)
    assert audit_gaps(journal.events) == []
    kinds = [e["kind"] for e in journal.events]
    assert kinds.count("provider_boundary_contract_asserted") == 3
    assert kinds.count(reuse.REUSED_KIND) == 18


def test_the_audit_walker_flags_broken_references():
    journal = Journal()
    journal.emit("provider_boundary_contract_asserted", request_id="r", boundary="qualified_request",
                 decision_digest="d")
    journal.emit(reuse.REUSED_KIND, request_id="r", boundary="qualified_request", contract_id="other",
                 request_sha256="sha256:a", asserted_sequence=1)
    journal.emit(reuse.REUSED_KIND, request_id="r", boundary="qualified_request", contract_id="d",
                 request_sha256="sha256:a", asserted_sequence=99)
    journal.emit("request_submitted", request_id="r", request_body_digest="sha256:b")
    journal.emit(reuse.REUSED_KIND, request_id="r", boundary="qualified_request", contract_id="d",
                 request_sha256="sha256:a", asserted_sequence=1)
    gaps = audit_gaps(journal.events)
    assert sorted(gaps) == [("dangling", 3), ("mismatch", 2), ("sha_differs_from_submission", 2),
                            ("sha_differs_from_submission", 3), ("sha_differs_from_submission", 5)]


def test_reuse_kind_is_registered_for_resume():
    from kernel_continuation_restart import __dict__ as restart_names
    text = open(restart_names["__file__"]).read()
    assert reuse.REUSED_KIND in text
    assert "provider_validate_reuse_shadow_mismatch" not in text


# --- wire string hygiene --------------------------------------------------------------------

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
