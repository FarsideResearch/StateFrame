"""Focused renderer regressions for obligation-close guidance."""
from __future__ import annotations

import json
import sys
import types
from collections.abc import Sequence
from types import SimpleNamespace

import kernel_work_record as work_record
from stateframe.engine.probes import react_repair


def _work_state() -> dict[str, object]:
    return {
        "schema": "stateframe-work-record/1",
        "goals": [{"id": "goal", "title": "Implement task", "status": "open", "fields": {}}],
        "steps": [],
        "decisions": [],
    }


def _payload(rendered: str) -> dict[str, object]:
    prefix, suffix = "[WORK RECORD]\n", "\n[/WORK RECORD]"
    assert rendered.startswith(prefix) and rendered.endswith(suffix)
    return json.loads(rendered[len(prefix):-len(suffix)])


class _Ledger:
    def __init__(self, items: list[dict[str, object]], *, graph: object | None = None) -> None:
        self._items = items
        self.graph = graph

    def open_items(self) -> list[dict[str, object]]:
        return self._items

    def cycles(self) -> tuple[object, ...]:
        return ()

    def current_clause(self) -> str:
        return ""


def _set_spec_switch(monkeypatch, enabled: bool) -> None:
    module = types.ModuleType("kernel_spec_obligations")
    module.enabled = lambda environ=None: enabled
    monkeypatch.setitem(sys.modules, "kernel_spec_obligations", module)


def test_open_spec_shows_close_instruction_only_while_obligations_are_open() -> None:
    rendered = work_record.render_open_spec([
        {"id": "O1", "status": "READY", "obligation": "restore the public value"},
    ])

    assert rendered.splitlines()[0] == "NEXT:"
    assert rendered.splitlines()[1] == work_record._SPEC_CLOSE_HINT
    assert "work incrementally; the ledger tracks the rest" in rendered
    assert work_record.render_open_spec([]) == ""


def test_work_record_is_byte_identical_when_spec_switch_is_off(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    _set_spec_switch(monkeypatch, False)
    state = _work_state()
    ledger = _Ledger([{"id": "O1", "status": "READY", "obligation": "must not render"}])

    baseline = work_record.render_work_record(state)
    with_ledger = work_record.render_work_record(state, spec_ledger=ledger)

    assert with_ledger == baseline


def test_each_next_item_has_its_own_test_prefix_and_counted_caps() -> None:
    items = [
        {"id": f"O{number}", "clause": "20", "kind": "concurrency",
         "status": "READY", "obligation": f"requirement {number}"}
        for number in range(1, 9)
    ]

    rendered = work_record.render_open_spec(items, cap_items=2, cap_bytes=512)
    lines = rendered.splitlines()
    next_items = [line for line in lines if ": requirement " in line]

    assert len(next_items) == 2
    assert "O1 [clause 20, concurrency] (test_O1_*): requirement 1" in next_items
    assert "O2 [clause 20, concurrency] (test_O2_*): requirement 2" in next_items
    assert "+6 open: concurrency 6" in lines
    assert len(rendered.encode("utf-8")) <= 512

    byte_capped = work_record.render_open_spec(items, cap_items=3, cap_bytes=160)
    assert "+8 open: concurrency 8" in byte_capped
    assert "work incrementally; the ledger tracks the rest" in byte_capped
    assert len(byte_capped.encode("utf-8")) <= 160


def test_next_requirement_keeps_full_text_when_it_fits_the_overall_cap() -> None:
    prefix = "Backfill must preserve existing tombstones during replay. "
    suffix = " Preserve tombstones created after the previous checkpoint."
    requirement = prefix + ("x" * (598 - len(prefix) - len(suffix))) + suffix
    assert len(requirement.encode("utf-8")) == 598
    rendered = work_record.render_open_spec([
        {"id": "O31", "status": "READY", "obligation": requirement},
    ])

    assert requirement in rendered


def test_ledger_and_graph_test_states_appear_on_their_next_items() -> None:
    ledger_rows = [
        {"id": "O12", "clause": "20", "kind": "concurrency", "status": "READY",
         "obligation": "preserve retry order", "regressions": [{
             "test": "tests/test_O12_retry.py::test_O12_retry", "edit": "change retry loop",
         }]},
        {"id": "O13", "clause": "20", "kind": "concurrency", "status": "READY",
         "obligation": "validate empty batches", "test_name": "test_O13_empty_batch",
         "vacuous": "O13's test asserts nothing about product behavior"},
    ]
    ledger_rendered = work_record.render_open_spec(ledger_rows)

    assert "(test_O12_retry red)" in ledger_rendered
    assert "(test_O13_empty_batch asserts nothing)" in ledger_rendered

    graph = SimpleNamespace(obligations=(
        SimpleNamespace(
            key="spec:O104", kind=SimpleNamespace(value="spec"),
            state=SimpleNamespace(value="MISSING"),
            metadata=(("id", "O104"), ("test", "test_O104_backoff")), reason=""),
        SimpleNamespace(
            key="spec:O105", kind=SimpleNamespace(value="spec"),
            state=SimpleNamespace(value="UNKNOWN"),
            metadata=(("id", "O105"), ("test", "test_O105_empty")),
            reason="O105's test asserts nothing about product behavior"),
    ))
    graph_rows = [
        {"id": "O104", "status": "READY", "obligation": "retain backoff"},
        {"id": "O105", "status": "READY", "obligation": "reject empty input"},
    ]
    graph_rendered = work_record.render_open_spec(graph_rows, obligation_graph=graph)

    assert "(test_O104_backoff red)" in graph_rendered
    assert "(test_O105_empty asserts nothing)" in graph_rendered


def test_frame_and_done_refusal_share_the_same_open_spec_render(monkeypatch) -> None:
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "on")
    _set_spec_switch(monkeypatch, True)
    ledger = _Ledger([
        {
            "id": "O12", "clause": "20", "kind": "concurrency", "status": "READY",
            "obligation": "preserve retry order", "regressions": [{
                "test": "tests/test_O12_retry.py::test_O12_retry", "edit": "change retry loop",
            }],
        },
        {
            "id": "O13", "clause": "20", "kind": "concurrency", "status": "READY",
            "obligation": "validate empty batches", "test_name": "test_O13_empty_batch",
            "vacuous": "O13's test asserts nothing about product behavior",
        },
    ])
    original = work_record.render_open_spec
    outputs: list[str] = []

    def render_spy(ledger_open: Sequence[object], **kwargs: object) -> str:
        rendered = original(ledger_open, **kwargs)
        outputs.append(rendered)
        return rendered

    monkeypatch.setattr(work_record, "render_open_spec", render_spy)
    frame_notice = _payload(work_record.render_work_record(
        _work_state(), spec_ledger=ledger))["notice"]
    refusal = react_repair._spec_refusal_text(ledger.open_items(), ledger.cycles(), "")

    assert len(outputs) == 2
    assert frame_notice == outputs[0] == outputs[1]
    assert frame_notice in refusal
    assert "(test_O12_retry red)" in refusal
    assert "(test_O13_empty_batch asserts nothing)" in refusal
