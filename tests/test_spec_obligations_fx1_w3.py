"""Regressions for obligation provenance and live linked-source preparation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from stateframe.engine import kernel_spec_obligations as spec


class _Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


def test_extraction_reanchors_clause_to_quote_offset_and_journals_coverage() -> None:
    task = "1. Keep alpha.\n2. Preserve beta."
    rows = [
        {
            "id": "O1",
            "clause": "1",
            "obligation": "Keep alpha.",
            "check": "assert alpha remains",
            "source": {"quote": "Keep alpha.", "clause": "1"},
        },
        {
            "id": "O2",
            "clause": "2",
            "obligation": "Keep alpha available to clause 2.",
            "check": "assert alpha remains available",
            "source": {"quote": "Keep alpha.", "clause": "2"},
        },
    ]
    journal = _Journal()

    obligations = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps(rows),
        window=4096,
        cap=512,
        journal=journal,
    )

    assert obligations[1].clause == "1"
    assert obligations[1].source is not None
    assert obligations[1].source["clause"] == "1"
    assert obligations[-1].clause == "2"

    kind, event = journal.events[-1]
    assert kind == "spec_obligations_extract"
    assert event["coverage"] == {"1": 2, "2": 1}
    source_notes = event["source_notes"]
    assert isinstance(source_notes, list)
    assert any("O2" in note and "corrected" in note for note in source_notes)

    from stateframe.engine.kernel_obligation_ledger import Ledger

    ledger = Ledger(obligations=[item.to_dict() for item in obligations], spec_text=task)
    Ledger.from_state(ledger.to_state(), spec_text=task)


def test_repeated_quote_anchors_each_obligation_to_its_declared_clause() -> None:
    task = "1. Return HTTP 400.\n2. Return HTTP 400."
    quote = "Return HTTP 400."
    rows = [
        {
            "id": f"O{index}", "clause": str(index),
            "obligation": f"Return HTTP 400 for clause {index}.",
            "check": f"assert clause {index} returns HTTP 400",
            "source": {"quote": quote, "clause": str(index)},
        }
        for index in (1, 2)
    ]
    journal = _Journal()

    extracted = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps(rows),
        window=4096,
        cap=512,
        journal=journal,
    )

    assert [item.clause for item in extracted] == ["1", "2"]
    assert [item.source["clause"] for item in extracted] == ["1", "2"]
    assert [item.source["start"] for item in extracted] == [
        task.index(quote), task.rindex(quote),
    ]
    assert journal.events[-1][1]["coverage"] == {"1": 1, "2": 1}


def _source_slot(key: str, *, text_length: int, ordinal: int, last_use: int):
    from kernel_read_receipts import ReceiptIdentity, line_digests_with_numbers
    from kernel_working_set_snapshot import SourceSlot

    payload = "x" * text_length + "\n"
    identity = ReceiptIdentity(
        key,
        "sha256:" + "1" * 64,
        1,
        1,
        0,
        len(payload.encode()),
        hashlib.sha256(payload.encode()).hexdigest(),
        None,
    )
    digests, numbers = line_digests_with_numbers(payload, 1)
    return SourceSlot(
        key=key,
        obligation_ids=(key,),
        identity=identity,
        payload=payload,
        page="[read page]\n" + payload,
        line_digests=digests,
        line_numbers=numbers,
        recovery_arguments=json.dumps({"path": key, "start_line": 1, "end_line": 1}).encode(),
        admission_ordinal=ordinal,
        last_use_ordinal=last_use,
        state="RESIDENT",
    )


def test_prepare_candidate_keeps_linked_priority_for_optional_sources() -> None:
    from kernel_working_set_allocator import DEFERRED, FULL
    from kernel_working_set_prepare import PreparedCandidate, prepare_candidate
    from kernel_working_set_render import render_assignment
    from kernel_working_set_snapshot import PreparationSnapshot

    linked = _source_slot("src/linked.py", text_length=700, ordinal=1, last_use=1)
    recent = _source_slot("src/recent.py", text_length=1100, ordinal=2, last_use=99)
    body = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Task: retain linked source"},
            {"role": "user", "content": "opaque suffix"},
        ],
        "max_tokens": 100,
    }
    snapshot = PreparationSnapshot(
        json.dumps(body).encode(),
        (linked, recent),
        "request",
        2,
        100_000,
        recovery_allowed=False,
    )

    floor = render_assignment(snapshot, {linked.key: DEFERRED, recent.key: DEFERRED})
    linked_only = render_assignment(snapshot, {linked.key: FULL, recent.key: DEFERRED})
    recent_only = render_assignment(snapshot, {linked.key: DEFERRED, recent.key: FULL})
    both = render_assignment(snapshot, {linked.key: FULL, recent.key: FULL})
    linked_cost = len(linked_only.wire) - len(floor.wire)
    recent_cost = len(recent_only.wire) - len(floor.wire)
    # The linked cost fits its half-budget quota; recent fits alone, while both do not.
    source_budget = max(2 * linked_cost, recent_cost)

    assert 0 < linked_cost < recent_cost <= source_budget < len(both.wire) - len(floor.wire)
    candidate_snapshot = replace(snapshot, byte_cap=len(floor.wire) + source_budget)

    result = prepare_candidate(
        candidate_snapshot,
        measure=lambda _wire: (0, 0, "test"),
        linked_keep_first=(linked.key,),
    )

    assert isinstance(result, PreparedCandidate), result
    assignment = dict(result.rendered.certificate.assignment)
    assert assignment[linked.key] == "FULL"
    assert assignment[recent.key] == "DEFERRED"


def test_prepare_live_uses_open_ledger_links_for_switch_on_allocation(
    tmp_path, monkeypatch,
) -> None:
    from types import SimpleNamespace

    from kernel_obligation_ledger import Ledger
    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_live import prepare_live
    from kernel_working_set_allocator import DEFERRED, FULL
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_render import render_assignment
    from kernel_working_set_snapshot import PreparationSnapshot
    import kernel_request_budget
    import kernel_working_set_shadow
    from stateframe.engine.probes import react_repair

    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    from _stateframe_home import isolated_stateframe_home

    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())
    source_root = tmp_path / "src"
    source_root.mkdir()
    (source_root / "linked.py").write_text("linked = True\n", encoding="utf-8")
    (source_root / "recent.py").write_text("recent = True\n", encoding="utf-8")

    row = {
        "id": "O1", "clause": "1", "obligation": "Keep linked source available.",
        "check": "Run test_O1_linked.", "depends_on": [],
        "files": ["src/linked.py"], "kind": "behavior",
    }
    ledger = Ledger(repo_root=tmp_path)
    assert ledger.apply({"op": "extracted", "obligations": [row]})["ok"] is True
    runtime = SimpleNamespace(
        spec_obligations=ledger,
        stateframe_spec_obligations_mode="on",
        _spec_obligations_extracted=(row,),
        _spec_obligation_graph=None,
        _check_output_receipts={},
        _request_source_closure={
            "paths": [], "units": [], "source_contents": {}, "revisions": {},
            "new_output_target": True,
            "workspace_authorization": {"scope": str(tmp_path), "generation": "0"},
        },
        owner=SimpleNamespace(root=tmp_path),
    )
    bolt = SimpleNamespace(_receipts=[], f2p_ids=(), unit_plan=None)
    react_repair._refresh_spec_obligations(
        {"_bridge_ordinary_brief": "1. Keep linked source available."},
        tmp_path, bolt, runtime,
    )
    assert runtime.linked_keep_first == ("src/linked.py",)

    body = {
        "model": "local", "max_tokens": 100, "tools": [], "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "Task: retain linked source"},
            {"role": "user", "content": '[StateFrame]\n{"state":{"framefit5":'
             '{"mode":"FRAME_ONLY","owner_protocol":{"admitted_actions":["read"]}}}}'},
            {"role": "assistant", "tool_calls": [{"id": "live", "type": "function",
                "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "live", "content": "read complete"},
            {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
        ],
    }
    linked = _source_slot("src/linked.py", text_length=700, ordinal=1, last_use=1)
    recent = _source_slot("src/recent.py", text_length=1100, ordinal=2, last_use=99)
    base_snapshot = PreparationSnapshot(
        json.dumps(body).encode(), (linked, recent), "linked-live", 2, 100_000,
        recovery_allowed=False,
    )
    floor = render_assignment(base_snapshot, {
        linked.key: DEFERRED, recent.key: DEFERRED,
    })
    linked_only = render_assignment(base_snapshot, {
        linked.key: FULL, recent.key: DEFERRED,
    })
    recent_only = render_assignment(base_snapshot, {
        linked.key: DEFERRED, recent.key: FULL,
    })
    both = render_assignment(base_snapshot, {linked.key: FULL, recent.key: FULL})
    linked_cost = len(linked_only.wire) - len(floor.wire)
    recent_cost = len(recent_only.wire) - len(floor.wire)
    source_budget = max(2 * linked_cost, recent_cost)
    assert 0 < linked_cost < recent_cost <= source_budget < len(both.wire) - len(floor.wire)
    snapshot = replace(base_snapshot, byte_cap=len(floor.wire) + source_budget)
    monkeypatch.setattr(kernel_working_set_shadow, "freeze_shadow",
                        lambda *_args, **_kwargs: snapshot)
    meter = RequestTokenMeter(disabled=True)
    meter.bind_request("linked-live", "linked-live")
    monkeypatch.setattr(kernel_request_budget, "_request_token_meter",
                        lambda *_args, **_kwargs: meter)
    journal = SimpleNamespace(emit=lambda *_args, **_kwargs: None)
    capture = SimpleNamespace(
        request_id="linked-live", step=1, journal=journal,
        request_action_contract={"admitted_tool_schemas": []},
        request_budget_final_wire={}, final_tool_surface=None,
    )

    _prepared_body, prepared = prepare_live(
        capture, runtime, body, dialect="llama.cpp", reasoning_mode="on",
    )

    assert verify_certificate(prepared.wire, prepared.rendered.certificate)
    assignment = dict(prepared.rendered.certificate.assignment)
    assert assignment[linked.key] == "FULL"
    assert assignment[recent.key] == "DEFERRED"
