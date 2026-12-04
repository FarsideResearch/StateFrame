"""Keep disclosure delivery tied to the final solver request bytes."""
from __future__ import annotations

import json
from types import SimpleNamespace

import kernel_first_green_disclosure as fgd
import kernel_wire_delivery as delivery
import pytest
from kernel_measurement import _serialize_final_request_body, _settle_wire_delivery

SWITCH = "STATEFRAME_FIRST_GREEN_DISCLOSURE_WIRE"
NAME = "first_green_disclosure"
GREEN = "pytest exit 0 — 1 passed"
BASE_WIRE = b'{"messages": [{"role": "user", "content": "Continue after verification."}]}'
DISCLOSURE = (
    'GREEN LOCK / open counterexamples disclosure: first green for revision "edited"; '
    'open counterexamples ["negative-input"]. If one remains, make a real source edit, '
    'read a file not read since the challenge, or run a new probe before done.'
)


class Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


@pytest.fixture(autouse=True)
def isolated_carrier():
    delivery.reset()
    delivery.reset_carry()
    yield
    delivery.reset()
    delivery.reset_carry()


def _runtime() -> SimpleNamespace:
    runtime = SimpleNamespace(
        journal=Journal(),
        stateframe_first_green_disclosure_mode="on",
        starting_binding={"product_revision": "parent"},
        product_revision="edited",
        open_counterexample_ids=lambda _frame: ["negative-input"],
    )
    runtime.binding = lambda: {"product_revision": runtime.product_revision}
    return runtime


def _wire(runtime, request_id, *, purpose="ORDINARY", append=True, extra=""):
    messages = [{"role": "user", "content": "Continue after verification."}]
    if extra:
        messages.append({"role": "user", "content": extra})
    if append:
        delivery.append_carried(messages, request_id=request_id, call_purpose=purpose)
    capture = SimpleNamespace(journal=runtime.journal, call_purpose=purpose)
    before = list(runtime.journal.events)
    wire = _serialize_final_request_body(
        {"messages": messages}, runtime=None, request_id=request_id, capture=capture)
    assert runtime.journal.events == before
    _settle_wire_delivery(wire, capture, request_id, submitted=True)
    return wire


@pytest.mark.parametrize("switch", [None, "off"])
def test_wire_off_matches_legacy_bytes_and_disclosure(monkeypatch, switch):
    if switch is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, switch)
    runtime = _runtime()

    assert fgd.decorate_test_result(runtime, GREEN) == GREEN + "\n" + DISCLOSURE
    assert fgd.current_disclosure(runtime) == DISCLOSURE
    assert _wire(runtime, "solver-1") == BASE_WIRE
    assert not delivery.carried_pending()
    assert not delivery.pending()
    assert [kind for kind, _ in runtime.journal.events] == [NAME]


def test_wire_on_delivers_each_new_disclosure_once_to_solver(monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    runtime = _runtime()
    assert fgd.decorate_test_result(runtime, GREEN) == GREEN
    assert fgd.decorate_test_result(runtime, GREEN) == GREEN  # Same revision.

    assert _wire(runtime, "side", purpose="design_call") == BASE_WIRE
    assert [kind for kind, _ in runtime.journal.events] == [NAME]
    sent = _wire(runtime, "solver-1", purpose="TERMINAL_SUBMIT")
    assert sent.count(json.dumps(DISCLOSURE).encode()) == 1
    assert _wire(runtime, "solver-1", purpose="TERMINAL_SUBMIT") == sent
    assert _wire(runtime, "solver-2") == BASE_WIRE

    runtime.product_revision = "revised"
    fgd.decorate_test_result(runtime, GREEN)
    assert b'first green for revision \\"revised\\"' in _wire(runtime, "solver-3")
    assert _wire(runtime, "solver-4") == BASE_WIRE
    receipts = [fields for kind, fields in runtime.journal.events if kind == NAME + "_delivered"]
    assert [(row["request_id"], row["revision"], row["content_bytes"]) for row in receipts] == [
        ("solver-1", "edited", len(DISCLOSURE.encode())),
        ("solver-3", "revised", len(DISCLOSURE.replace('"edited"', '"revised"').encode())),
    ]


@pytest.mark.parametrize("other_text", [
    "GREEN LOCK: public checks green",
    "GREEN LOCK / open counterexamples disclosure: first green",
])
def test_folded_disclosure_records_missed_even_with_other_green_lock_text(monkeypatch, other_text):
    monkeypatch.setenv(SWITCH, "on")
    runtime = _runtime()
    fgd.decorate_test_result(runtime, GREEN)

    # Bypass carrier insertion to model folding, then settle the actual submitted bytes.
    wire = _wire(runtime, "folded", append=False, extra=other_text)
    assert json.dumps(DISCLOSURE).encode() not in wire
    assert [kind for kind, _ in runtime.journal.events] == [NAME, "content_delivery_missed"]
    assert runtime.journal.events[-1][1]["content"] == NAME
