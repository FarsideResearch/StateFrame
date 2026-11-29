"""Exact floor/core adapter and bounded complete-candidate token admission."""
from dataclasses import replace
import hashlib
import json

import pytest

from kernel_read_receipts import ReceiptIdentity, line_digests_with_numbers
from kernel_working_set_allocator import FULL, DEFERRED
from kernel_working_set_snapshot import PreparationSnapshot, SourceSlot
from kernel_working_set_render import render_assignment
from kernel_working_set_prepare import (
    Blocked, Measurement, PreparedCandidate, prepare_candidate,
)
from kernel_working_set_stop import ReasonCode


def source(key, text="x" * 1000 + "\n", state="RESIDENT", ordinal=1):
    identity = ReceiptIdentity(key + ".py", "sha256:" + "1" * 64, 1, 1,
        0, len(text.encode()), hashlib.sha256(text.encode()).hexdigest(), None)
    digests, numbers = line_digests_with_numbers(text, 1)
    return SourceSlot(key, (key,), identity, text, "[read page]\n" + text,
        digests, numbers, json.dumps({"path": key + ".py", "start_line": 1,
        "end_line": 1}).encode(), ordinal, ordinal, state)


def snapshot(*sources, **kwargs):
    body = {"model": "local", "messages": [{"role": "system", "content": "system"},
        {"role": "user", "content": "Task: fix"},
        {"role": "user", "content": "opaque suffix"}], "max_tokens": 100}
    return PreparationSnapshot(json.dumps(body).encode(), tuple(sources),
        "request", 1, kwargs.pop("byte_cap", 100_000), **kwargs)


def test_degradation_domain_cache_tracks_new_pageable_snapshot():
    from kernel_working_set_allocator import DEGRADED
    from kernel_working_set_cache import independent, transaction
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import domain

    slot = source("cached", "x" * 1000 + "\n", state="RESIDENT")
    full_only = snapshot(slot, protected_paths=("cached.py",))
    pageable = replace(full_only, degrade_due_keys=(slot.key,))
    body = json.loads(pageable.fixed_body)
    body["messages"][-1]["content"] += "z" * 448
    pageable = replace(pageable, fixed_body=json.dumps(body).encode())
    certified_page = render_assignment(pageable, {slot.key: DEGRADED})
    assert len(certified_page.wire) == 1_231
    assert verify_certificate(certified_page.wire, certified_page.certificate)
    pageable = replace(pageable, byte_cap=1_250)

    def prepare_after_domain_lookup():
        assert domain(full_only, slot) == (FULL,)
        assert domain(pageable, slot) == (FULL, DEGRADED)
        return prepare_candidate(pageable, measure=lambda _wire: Measurement(0, 0, "test"))

    for oracle in (transaction, independent):
        result = oracle(prepare_after_domain_lookup)()
        assert isinstance(result, PreparedCandidate), result
        assert result.floor_bytes == 1_231
        assert result.total_bytes <= pageable.byte_cap
        assert verify_certificate(result.wire, result.rendered.certificate)


@pytest.mark.parametrize("hero_source_evidence", [False, True], ids=["hero-off", "hero-on"])
def test_read_memory_pressure_reduction_is_hero_only(hero_source_evidence):
    from kernel_working_set_prepare import _envelope_variant_groups

    memory = [{"receipt": f"read-{index}"} for index in range(12)]
    payload = {"state": {"framefit5": {}, "read_memory": memory}}
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "frame\n" + json.dumps(payload)},
        {"role": "user", "content": "Task: inspect"},
        {"role": "user", "content": "opaque suffix"},
    ]
    body = {"model": "local", "messages": messages, "max_tokens": 100}
    frozen = replace(snapshot(byte_cap=1, hero_source_evidence=hero_source_evidence),
                     fixed_body=json.dumps(body).encode(), insertion_index=3,
                     truth_message_indexes=(1,))
    variants = tuple(variant for group in _envelope_variant_groups(frozen) for variant in group)
    states = []
    for variant in variants:
        content = json.loads(variant.fixed_body)["messages"][1]["content"]
        payload = json.loads(content.partition("\n")[2])
        states.append(payload["state"])

    if hero_source_evidence:
        assert any(state.get("read_memory") == []
                   and state.get("read_memory_omitted") == len(memory) for state in states)
    else:
        assert states
        assert all(state.get("read_memory") == memory for state in states)
        assert all(state.get("read_memory_omitted", 0) == 0 for state in states)


def test_floor_infeasible_uses_exact_wire_and_never_measures_tokens():
    snap = snapshot(source("a", state="DUE"), byte_cap=1)
    calls = []
    result = prepare_candidate(snap, measure=lambda wire: calls.append(wire))
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.FLOOR_INFEASIBLE
    assert result.floor_bytes >= len(result.proof.mandatory_wire)
    result.proof.validate()
    assert not calls


def test_unproven_policy_minimum_cannot_certify_mandatory_impossibility(monkeypatch):
    import kernel_working_set_prepare as adapter
    original = snapshot(source("a", "v\n"))
    full = render_assignment(original, {"a": FULL})
    deferred = render_assignment(original, {"a": DEFERRED})
    assert len(full.wire) < len(deferred.wire)
    snap = replace(original, byte_cap=len(full.wire))
    # Simulate a coupled local minimum hiding a smaller assignment. Both
    # candidates carry real valid certificates; only the policy search errs.
    monkeypatch.setattr(adapter, "_minimum_completion",
        lambda _snapshot, _slots: ({"a": DEFERRED}, deferred))
    result = prepare_candidate(snap)
    assert isinstance(result, PreparedCandidate)
    assert result.wire == full.wire


def test_over_cap_full_source_is_degraded_instead_of_blocking():
    # Production-shaped floor: fixed/layout is about 58.6 KB, then a 19.5 KB
    # full_source read pushes the exact request above the 82,026-byte cap.
    source_text = "".join(f"def symbol_{n:04d}(): return {n}\n" for n in range(760))
    slot = source("app/store", source_text, state="DUE")
    slot = replace(slot, identity=replace(slot.identity,
        last_line=len(source_text.splitlines()), byte_end=len(source_text.encode())))
    body = {"model": "local", "messages": [
        {"role": "system", "content": "x" * 58_600},
        {"role": "user", "content": "Task: update symbol_0600"},
        {"role": "user", "content": "opaque suffix"}], "max_tokens": 100}
    snap = PreparationSnapshot(json.dumps(body).encode(), (slot,), "request", 2,
                               82_026)
    assert len(render_assignment(snap, {slot.key: FULL}).wire) > snap.byte_cap

    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))

    assert isinstance(result, PreparedCandidate), getattr(result, "reason", result)
    assert result.total_bytes <= snap.byte_cap
    assert "WORKING_SET_ALLOCATION_BLOCKED" not in json.dumps(result.__dict__, default=str)
    assert dict(result.rendered.certificate.assignment)[slot.key] == "DEGRADED"
    route = json.loads(result.rendered.certificate.witnesses[0].recovery_arguments)
    witness = result.rendered.certificate.witnesses[0]
    carrier = json.loads(result.wire)["messages"][witness.message_index]["content"].encode()
    excerpt = carrier[witness.payload_start:witness.payload_end].decode()
    assert "def symbol_0600()" in excerpt or route["start_line"] <= 601 <= route["end_line"]
    assert b"start_line" in result.wire and b"expected_revision" in result.wire
    assert b"returned cursor to page the remaining source" in result.wire


def test_under_cap_due_source_keeps_the_exact_full_wire():
    text = "".join(f"def symbol_{n:04d}(): return {n}\n" for n in range(760))
    slot = source("app/store", text, state="DUE")
    slot = replace(slot, identity=replace(slot.identity,
        last_line=len(text.splitlines()), byte_end=len(text.encode())))
    snap = snapshot(slot, byte_cap=100_000)
    expected = render_assignment(snap, {slot.key: FULL}).wire

    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))

    assert isinstance(result, PreparedCandidate)
    assert result.wire == expected


def test_over_cap_replay_fills_wire_with_a_certified_prefix_and_advancing_cursor():
    from kernel_completion_owner import _registry_schemas
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot

    path = "catalog.py"
    raw = "".join(f'ITEM_{i:03d} = "sample \\u2603"\n' for i in range(720)).encode()
    # The source also exercises escaped quotes, backslashes and non-ASCII text.
    raw = raw.replace(b"sample ", "sample ☃ ".encode())
    original = deliver_source(raw, path, 0, args={"max_lines": 720, "max_chars": 64_000})
    assert original.content.encode() == raw
    slot = read_admission_slot(original, path=path, arguments={"path": path}, ordinal=1)
    schema = dict(_registry_schemas())["read"]
    body = {"model": "local", "messages": [
        {"role": "system", "content": "x" * 58_000},
        {"role": "user", "content": "Task: inspect the catalog"},
        {"role": "user", "content": "Continue."},
    ], "max_tokens": 100}
    snap = PreparationSnapshot(json.dumps(body).encode(), (slot,), "request", 2, 82_026,
                               recovery_schema=json.dumps(schema).encode())
    richest = render_assignment(snap, {slot.key: FULL})
    breakdown = dict(richest.section_breakdown)
    assert 58_000 <= breakdown["fixed_and_layout"] < 59_000
    assert 19_000 <= len(raw) < 25_000
    assert len(richest.wire) > snap.byte_cap

    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    from kernel_working_set_live import degradation_receipts

    receipt, = degradation_receipts(result)
    witness, = result.rendered.certificate.witnesses
    assert witness.payload_start is not None and witness.payload_end is not None
    row = json.loads(result.wire)["messages"][witness.message_index]["content"].encode()
    prefix = row[witness.payload_start:witness.payload_end]
    assert prefix == raw[:len(prefix)]
    assert receipt["page_lines"] > 2 * 9 and receipt["page_chars"] > 2 * 578
    assert receipt["page_bytes"] == len(prefix)
    assert receipt["total"] == result.total_bytes <= receipt["cap"] == 82_026
    following = deliver_source(raw, path, 0, args=receipt["read_arguments"])
    assert following.metadata["byte_start"] == len(prefix)
    assert following.content and raw == prefix + following.content.encode()
    assert prepare_candidate(snap, measure=lambda wire: (1, 0, "test")).wire == result.wire

    from kernel_working_set_allocator import DEGRADED
    longer = replace(result.rendered.certificate.snapshot,
                     degrade_excerpts=((slot.key, receipt["page_chars"] + 1),))
    assert len(render_assignment(longer, {slot.key: DEGRADED}).wire) > snap.byte_cap


def test_smaller_excerpt_fits_when_previous_layout_floor_exceeds_cap():
    slot = source("sample", "x" * 1_200, state="DUE")
    snap = snapshot(slot, byte_cap=880)
    original = render_assignment(snap, {slot.key: FULL})
    assert len(original.wire) > snap.byte_cap

    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    witness, = result.rendered.certificate.witnesses
    assert witness.mode == "DEGRADED"
    assert witness.payload_start is not None and witness.payload_end > witness.payload_start
    assert len(result.wire) <= snap.byte_cap


@pytest.mark.parametrize("max_chars", [16_000, 64_000])
def test_degraded_symbol_cursor_stays_within_the_requested_symbol(max_chars):
    from kernel_completion_owner import _registry_schemas
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot

    path = "sample.py"
    raw = ("def item():\n    return '" + "a" * 20_000 + "'\n\nOTHER = 3\n").encode()
    args = {"path": path, "symbol": "item", "max_chars": max_chars}
    original = deliver_source(raw, path, 0, args=args)
    assert original.metadata["scope_end_line"] == 2
    slot = read_admission_slot(original, path=path, arguments=args, ordinal=1)
    snap = snapshot(slot, byte_cap=82_026,
                    recovery_schema=json.dumps(dict(_registry_schemas())["read"]).encode())
    body = json.loads(snap.fixed_body)
    body["messages"][0]["content"] = "x" * 70_000
    snap = replace(snap, fixed_body=json.dumps(body).encode())
    assert len(render_assignment(snap, {slot.key: FULL}).wire) > snap.byte_cap

    result = prepare_candidate(snap, measure=lambda _: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    from kernel_working_set_live import degradation_receipts

    receipt, = degradation_receipts(result)
    following = deliver_source(raw, path, 0, args=receipt["read_arguments"])
    assert following.metadata["byte_start"] == receipt["page_bytes"]
    assert following.metadata["scope_end_line"] == original.metadata["scope_end_line"]
    assert (raw[:receipt["page_bytes"]] + following.content.encode()) == raw.split(b"\n\n")[0] + b"\n"
    assert following.metadata["next_cursor"] is None


def test_token_pressure_keeps_source_in_an_admitted_degraded_read():
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot

    path = "table.txt"
    raw = (("sample " * 200 + "\n") * 18).encode()
    capture = deliver_source(raw, path, 0, args={"max_chars": 64_000})
    slot = read_admission_slot(capture, path=path, arguments={"path": path}, ordinal=1)
    body = {"model": "local", "messages": [
        {"role": "system", "content": "b" * 60_000},
        {"role": "user", "content": "Task: inspect table.txt"},
    ], "max_tokens": 100}
    snap = replace(snapshot(slot, byte_cap=82_026), fixed_body=json.dumps(body).encode(),
                   prompt_limit=33_000)

    def measure(wire):
        return 30_000 + max(0, len(wire) - 61_000), 0, "test"

    result = prepare_candidate(snap, measure=measure)
    if isinstance(result, Blocked):
        # Older engines refuse this full-only layout before any token measurement.
        assert not hasattr(PreparationSnapshot, "degrade_due_keys")
        assert result.reason is ReasonCode.FLOOR_INFEASIBLE
        assert result.floor_bytes > snap.byte_cap and not result.trials
        return

    from kernel_working_set_allocator import DEGRADED

    certified = result.rendered.certificate
    witness, = certified.witnesses
    assert witness.mode == "DEGRADED"
    feasible = replace(certified.snapshot, degrade_excerpts=((slot.key, 3_000),))
    larger = render_assignment(feasible, {slot.key: DEGRADED})
    assert len(larger.wire) <= snap.byte_cap and measure(larger.wire)[0] <= snap.prompt_limit
    assert witness.payload_start is not None and witness.payload_end - witness.payload_start >= 1_500


def test_over_cap_degradation_rejects_a_positional_only_schema_without_revision_binding():
    text = "".join(f"def symbol_{n:04d}(): return {n}\n" for n in range(760))
    slot = source("app/store", text, state="DUE")
    slot = replace(slot, identity=replace(slot.identity,
        last_line=len(text.splitlines()), byte_end=len(text.encode())))
    body = {"model": "local", "messages": [
        {"role": "system", "content": "x" * 58_600},
        {"role": "user", "content": "Task: update symbol_0600"},
        {"role": "user", "content": "opaque suffix"}], "max_tokens": 100}
    schema = {"type": "object", "required": ["path"], "additionalProperties": False,
              "properties": {"path": {"type": "string"},
                             "start_line": {"type": "integer"},
                             "end_line": {"type": "integer"}}}
    snap = PreparationSnapshot(json.dumps(body).encode(), (slot,), "request", 2,
        82_026, recovery_schema=json.dumps(schema).encode())

    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))

    assert isinstance(result, Blocked)
    assert result.reason is not getattr(ReasonCode, "NO_PROGRESS", None)



def test_irreducible_fixed_floor_is_not_reported_as_policy_domain_exhaustion():
    body = {"model": "local", "messages": [
        {"role": "system", "content": "x" * 82_100},
        {"role": "user", "content": "Task: fix"},
        {"role": "user", "content": "opaque suffix"}], "max_tokens": 100}
    result = prepare_candidate(PreparationSnapshot(
        json.dumps(body).encode(), (), "request", 2, 82_026))

    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.FLOOR_INFEASIBLE
    assert result.proof is not None


def test_immutable_envelope_can_prove_floor_failure_with_optional_slots():
    result = prepare_candidate(snapshot(source("a"), byte_cap=1))
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.FLOOR_INFEASIBLE
    result.proof.validate()


def test_shared_full_carrier_can_be_cheaper_than_independent_notice_costs():
    a = source("a", "v\n")
    b = replace(a, key="b", obligation_ids=("b",), admission_ordinal=2)
    original = snapshot(a, b)
    full = render_assignment(original, {"a": FULL, "b": FULL}, "plain")
    snap = replace(original, byte_cap=len(full.wire))
    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate)
    assert result.total_bytes <= snap.byte_cap


def test_floor_considers_simultaneous_removal_of_shared_notice_shell(monkeypatch):
    from types import SimpleNamespace
    import kernel_working_set_prepare as adapter
    from kernel_working_set_allocator import DEFERRED, PriorityTier, Slot

    snap = snapshot(source("a"), source("b", ordinal=2))
    slots = tuple(Slot(s.key, "product", PriorityTier.OPTIONAL,
        s.admission_ordinal, s.last_use_ordinal, ((FULL, 1), (DEFERRED, 0)))
        for s in snap.sources)
    # Two independent promotions each grow the wire. Together they eliminate
    # the aggregate omission shell and make the whole request smaller.
    def render(_snapshot, modes):
        full = sum(mode == FULL for mode in modes.values())
        return SimpleNamespace(wire=b"x" * {0: 100, 1: 105, 2: 90}[full])
    monkeypatch.setattr(adapter, "_best_render", render)
    modes, floor = adapter._minimum_completion(snap, slots)
    assert set(modes.values()) == {FULL}
    assert len(floor.wire) == 90


def test_whole_wire_cost_never_admits_over_cap_at_count_digit_boundary():
    sources = tuple(source(str(i), ordinal=i + 1) for i in range(12))
    snap = snapshot(*sources)
    full = render_assignment(snap, {s.key: FULL for s in sources}, "plain")
    snap = replace(snap, byte_cap=len(full.wire) - 1)
    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate)
    assert result.total_bytes == len(result.rendered.wire) <= snap.byte_cap
    assert not result.fits_without_degrade


def test_smallest_candidate_is_measured_even_after_ratio_skips_below_it():
    snap = snapshot(*(source(str(i), ordinal=i + 1) for i in range(15)), prompt_limit=100)
    calls = []
    def measure(wire):
        calls.append(wire)
        # The ratio collapses the search cap below every possible candidate.
        return (1_000_000, 0, "test")
    result = prepare_candidate(snap, measure=measure)
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED
    assert 1 <= len(calls)
    assert len(calls[-1]) == result.floor_bytes
    assert result.proof is None


def test_token_admission_searches_past_eight_rejected_candidates():
    markers = tuple(f"TOKEN_SOURCE_{i:02d}".encode() for i in range(15))
    sources = tuple(source(str(i), marker.decode() + " = " + "x" * 1_200 + "\n",
                           ordinal=i + 1) for i, marker in enumerate(markers))
    snap = snapshot(*sources, prompt_limit=100_000)
    calls = []

    def measure(wire):
        visible = sum(marker in wire for marker in markers)
        calls.append((wire, visible))
        # Nine larger representations and the all-deferred floor exceed the
        # exact limit before this intermediate assignment becomes admissible.
        return (1 if 1 <= visible <= 6 else 100_001, 0, "tokenize")

    result = prepare_candidate(snap, measure=measure)

    assert isinstance(result, PreparedCandidate)
    assert len(calls) > 8
    assert sum(visible > 6 or visible == 0 for _, visible in calls) > 8
    assert 1 <= sum(marker in result.wire for marker in markers) <= 6


def test_tokenizer_identity_change_mid_search_restarts_without_a_search_budget():
    markers = tuple(f"IDENTITY_SOURCE_{i:02d}".encode() for i in range(15))
    sources = tuple(source(str(i), marker.decode() + " = " + "x" * 1_200 + "\n",
                           ordinal=i + 1) for i, marker in enumerate(markers))
    snap = replace(snapshot(*sources, prompt_limit=100_000), tokenizer_identity="first")
    calls = []

    def measure(wire):
        visible = sum(marker in wire for marker in markers)
        identity = "first" if not calls else "second"
        calls.append((wire, identity))
        return Measurement(1 if 1 <= visible <= 6 else 100_001, 0, "tokenize", identity)

    result = prepare_candidate(snap, measure=measure)

    assert isinstance(result, PreparedCandidate)
    assert len(calls) > 8
    assert calls[0][0] == calls[2][0]  # The in-flight candidate is replayed under the new identity.
    assert result.rendered.certificate.snapshot.tokenizer_identity == "second"


def test_identity_restart_rebuilds_the_exact_single_slot_floor(monkeypatch):
    import kernel_working_set_prepare as adapter

    snap = replace(snapshot(source("a"), prompt_limit=100), tokenizer_identity="first")
    slot, = adapter.propose_slots(snap)
    candidates = tuple((mode, adapter._best_render(snap, {slot.key: mode}))
                       for mode, _cost in slot.allowed)
    _, exact = min(candidates, key=lambda item: len(item[1].wire))
    large_mode, large = max(candidates, key=lambda item: len(item[1].wire))
    assert len(exact.wire) < len(large.wire)
    monkeypatch.setattr(adapter, "_minimum_completion",
                        lambda _snapshot, _slots: ({slot.key: large_mode}, large))

    calls = []

    def measure(wire):
        calls.append(wire)
        return Measurement(1_000, 0, "tokenize", "second")

    result = prepare_candidate(snap, measure=measure)

    assert isinstance(result, Blocked)
    assert result.floor_bytes == len(exact.wire)
    assert calls[-1] == exact.wire


def test_interrupted_search_replays_to_the_same_admission():
    markers = tuple(f"REPLAY_SOURCE_{i:02d}".encode() for i in range(15))
    sources = tuple(source(str(i), marker.decode() + " = " + "x" * 1_200 + "\n",
                           ordinal=i + 1) for i, marker in enumerate(markers))
    snap = snapshot(*sources, prompt_limit=100_000)
    interrupted_calls = 0

    def interrupted_measure(wire):
        nonlocal interrupted_calls
        interrupted_calls += 1
        if interrupted_calls == 4:
            raise KeyboardInterrupt("simulated process death during token search")
        visible = sum(marker in wire for marker in markers)
        return (1 if 1 <= visible <= 6 else 100_001, 0, "tokenize")

    with pytest.raises(KeyboardInterrupt):
        prepare_candidate(snap, measure=interrupted_measure)

    replay_calls = []

    def replay_measure(wire):
        replay_calls.append(wire)
        visible = sum(marker in wire for marker in markers)
        return (1 if 1 <= visible <= 6 else 100_001, 0, "tokenize")

    resumed = prepare_candidate(snap, measure=replay_measure)
    uninterrupted_calls = []

    def uninterrupted_measure(wire):
        uninterrupted_calls.append(wire)
        visible = sum(marker in wire for marker in markers)
        return (1 if 1 <= visible <= 6 else 100_001, 0, "tokenize")

    uninterrupted = prepare_candidate(snap, measure=uninterrupted_measure)

    assert isinstance(resumed, PreparedCandidate)
    assert isinstance(uninterrupted, PreparedCandidate)
    assert resumed.wire == uninterrupted.wire
    assert replay_calls == uninterrupted_calls
    assert len(replay_calls) > 8


def test_three_hundred_sources_exhaust_by_candidate_measurements():
    sources = tuple(source(f"large/{i:03d}", f"VALUE_{i:03d} = " + "x" * 500 + "\n",
                           ordinal=i + 1) for i in range(300))
    snap = snapshot(*sources, prompt_limit=100, byte_cap=200_000)
    calls = []

    def measure(wire):
        calls.append(wire)
        return (1_000_000, 0, "tokenize")

    result = prepare_candidate(snap, measure=measure)

    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED
    assert 1 <= len(calls) <= 3
    assert len(calls[-1]) == result.floor_bytes


def test_verified_byte_bound_is_never_a_successful_token_measurement():
    result = prepare_candidate(snapshot(source("a")),
        measure=lambda wire: (1, 0, "verified_byte_bound"))
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED


def test_frame_and_output_context_limits_are_admitted_together():
    snap = snapshot(source("a", state="DUE"), prompt_limit=100,
                    frame_limit=10, context_limit=200)
    result = prepare_candidate(snap, measure=lambda wire: Measurement(60, 11, "test"))
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.TOKEN_ADMISSION_SEARCH_EXHAUSTED
    result = prepare_candidate(snap, measure=lambda wire: Measurement(101, 9, "test"))
    assert isinstance(result, Blocked)  # 101 prompt + 100 allocated output > 200
    result = prepare_candidate(snap, measure=lambda wire: Measurement(100, 10, "test"))
    assert isinstance(result, PreparedCandidate)
    assert json.loads(result.wire)["max_tokens"] == 100
    # Normalize output before cost/certification, then prove that exact body.
    smaller = prepare_candidate(replace(snap, context_limit=150),
        measure=lambda wire: Measurement(100, 10, "test"))
    assert isinstance(smaller, PreparedCandidate)
    assert json.loads(smaller.wire)["max_tokens"] == 50


def test_contract_failure_does_not_try_to_repair_source_or_identity():
    calls = []
    def measure(wire):
        calls.append(wire)
        return Measurement(1, 0, "test", contract_valid=False)
    result = prepare_candidate(snapshot(source("a")), measure=measure)
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.PREPARATION_CONTRACT_FAILURE
    assert len(calls) == 1


def test_measurement_identity_can_change_once_without_resetting_budget():
    calls = []
    def measure(wire):
        calls.append(wire)
        return Measurement(1, 0, "test", tokenizer_identity=str(len(calls)))
    snap = replace(snapshot(source("a")), tokenizer_identity="initial")
    result = prepare_candidate(snap, measure=measure)
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.PREPARATION_CONTRACT_FAILURE
    assert len(calls) == 2


@pytest.mark.parametrize("initial,expected_calls", [("initial", 2), ("", 1)])
def test_admitted_certificate_binds_the_selected_tokenizer(initial, expected_calls):
    calls = []
    def measure(wire):
        calls.append(wire)
        return Measurement(1, 0, "test", tokenizer_identity="new-authority")
    snap = replace(snapshot(source("a")), tokenizer_identity=initial)
    result = prepare_candidate(snap, measure=measure)
    assert isinstance(result, PreparedCandidate)
    assert len(calls) == expected_calls
    assert result.rendered.certificate.snapshot.tokenizer_identity == "new-authority"
    assert result.measurement.tokenizer_identity == "new-authority"


def test_offline_measurement_is_labelled_calibrated_bytes():
    result = prepare_candidate(snapshot(source("a")))
    assert isinstance(result, PreparedCandidate)
    assert result.measurement.method == "calibrated_bytes"


@pytest.mark.parametrize("bad", [(-1, 0, "test"), (True, 0, "test"), (1, -1, "test")])
def test_invalid_measurements_fail_closed(bad):
    result = prepare_candidate(snapshot(source("a")), measure=lambda wire: bad)
    assert isinstance(result, Blocked)
    assert result.reason is ReasonCode.PREPARATION_CONTRACT_FAILURE


def test_native_read_is_replaced_in_place_by_a_revision_bound_degradation():
    from kernel_completion_owner import _registry_schemas, validate_json_schema
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_slot
    from kernel_working_set_proof import verify_messages

    raw = b"".join(f"VALUE_{n:04d} = {n}\n".encode() for n in range(1000))
    page = deliver_source(raw, "store.py", 0, args={"max_lines": 850, "max_chars": 40_000})
    slot = read_admission_slot(page, path="store.py", arguments={"path": "store.py"}, ordinal=1)
    schema = dict(_registry_schemas())["read"]
    call = {"id": "read-1", "type": "function", "function": {
        "name": "read", "arguments": '{"path":"store.py"}'}}
    body = {"model": "local", "messages": [
        {"role": "system", "content": "x" * 70_000},
        {"role": "user", "content": "Task: update the store"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "name": "read", "tool_call_id": "read-1", "content": page.text},
        {"role": "user", "content": "Continue."},
    ], "max_tokens": 100}
    snap = PreparationSnapshot(json.dumps(body).encode(), (slot,), "request", 2, 82_026,
                               recovery_schema=json.dumps(schema).encode())
    full = render_assignment(snap, {slot.key: FULL}).wire
    assert len(full) > snap.byte_cap
    under_cap = prepare_candidate(replace(snap, byte_cap=len(full)), measure=lambda wire: (1, 0, "test"))
    assert under_cap.wire == full

    result = prepare_candidate(snap, measure=lambda wire: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    certificate = result.rendered.certificate
    witness, = certificate.witnesses
    assert witness.mode == "DEGRADED"
    rows = json.loads(result.wire)["messages"]
    assert verify_messages(rows, certificate)
    tool, = [row for row in rows if row["role"] == "tool"]
    assert tool["tool_call_id"] == "read-1"
    assert page.content not in tool["content"]
    route = json.loads(witness.recovery_arguments)
    assert not validate_json_schema(schema, route)
    observed = deliver_source(raw, "store.py", 0, args=route)
    assert 0 < len(observed.content) < len(page.content)
    assert deliver_source(raw + b"\n", "store.py", 0, args=route).result_class == "READ_CURSOR_STALE"
    follow = {**route, "cursor": observed.metadata["next_cursor"]}
    following = deliver_source(raw, "store.py", 0, args=follow)
    assert following.metadata["start_line"] > observed.metadata["start_line"]
    assert following.metadata["next_cursor"] != follow["cursor"]


def test_pressure_reuses_exact_covering_source_for_protected_closure_units():
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import read_admission_floor, read_admission_slot

    raw = b"".join(f"VALUE_{n:04d} = {n}\n".encode() for n in range(260))
    path = "source.py"
    full_page = deliver_source(raw, path, 0, args={"max_lines": 260})
    retained = read_admission_slot(full_page, path=path, arguments={"path": path}, ordinal=1)
    retained = replace(retained, state="RESIDENT")
    units = []
    for index in range(2, 42, 2):
        args = {"path": path, "start_line": index, "end_line": index}
        page = deliver_source(raw, path, 0, args=args)
        unit = read_admission_slot(page, path=path, arguments=args, ordinal=index)
        units.append(replace(unit, state="CLOSURE",
                             page=unit.page + "\n" + "window metadata " * 30))
    raw_fresh = b"z = 0\n" * 1000
    fresh_page = deliver_source(raw_fresh, "fresh.py", 0, args={"max_lines": 1000})
    fresh = read_admission_slot(fresh_page, path="fresh.py", arguments={"path": "fresh.py"}, ordinal=44)
    snap = snapshot(retained, *units, byte_cap=10_000, protected_paths=(path,))
    admission = read_admission_floor(snap, ((fresh, None),), require_feasible=True,
                                     measure=lambda wire: (1, 0, "test"),
                                     **({"allow_degradation": True} if "allow_degradation" in
                                        __import__("inspect").signature(read_admission_floor).parameters else {}))
    assert admission is not None
    result = prepare_candidate(replace(snap, sources=(*snap.sources, fresh)),
                               measure=lambda wire: (1, 0, "test"))
    assert isinstance(result, PreparedCandidate), result
    assert result.total_bytes <= snap.byte_cap
    witnesses = {w.slot_id: w for w in result.rendered.certificate.witnesses}
    assert witnesses[fresh.key].mode == "DEGRADED"
    for unit in units:
        assert witnesses[unit.key].mode == "FULL"
        assert witnesses[unit.key].message_index == witnesses[retained.key].message_index


def _parent_policy_floor(snap):
    """The parent policy floor, before over-cap degradation adds modes."""
    from kernel_working_set_prepare import _minimum_completion
    from kernel_working_set_render import propose_slots

    slots = tuple(propose_slots(snap))
    return _minimum_completion(snap, slots)


def _zero_token_measurement(_wire):
    # Isolate byte admission from token and context policies in these tests.
    return Measurement(0, 0, "test")


def test_case_23_keeps_the_parent_minimum_and_prepares():
    from test_working_set_performance import random_cases

    snap, _assignments = random_cases()[22]
    _parent_modes, parent_floor = _parent_policy_floor(snap)
    assert snap.byte_cap == 1_980
    assert len(parent_floor.wire) == 1_930

    result = prepare_candidate(snap, measure=_zero_token_measurement)

    assert isinstance(result, PreparedCandidate), result
    assert result.floor_bytes <= len(parent_floor.wire)
    assert result.total_bytes <= snap.byte_cap


def test_case_23_keeps_parent_floor_after_tokenizer_identity_binding():
    from test_working_set_performance import random_cases

    snap, _assignments = random_cases()[22]
    result = prepare_candidate(
        snap,
        measure=lambda _wire: Measurement(0, 0, "tokenize", "fixture-tokenizer"),
    )

    assert isinstance(result, PreparedCandidate), result
    assert result.floor_bytes == 1_930
    assert result.total_bytes == 1_930
    assert result.rendered.certificate.snapshot.tokenizer_identity == "fixture-tokenizer"


def test_random_degradation_floors_never_exceed_parent_policy_floor():
    from test_working_set_performance import random_cases

    for index, (snap, _assignments) in enumerate(random_cases(), start=1):
        _parent_modes, parent_floor = _parent_policy_floor(snap)
        result = prepare_candidate(snap, measure=_zero_token_measurement)

        assert result.floor_bytes <= len(parent_floor.wire), (
            index, result.floor_bytes, len(parent_floor.wire), snap.byte_cap)
        if len(parent_floor.wire) <= snap.byte_cap:
            assert isinstance(result, PreparedCandidate), (
                index, type(result).__name__, result.floor_bytes, snap.byte_cap)
