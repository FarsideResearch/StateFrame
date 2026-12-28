"""Single witness credits follow the accepted response to the exact physical attempt."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import kernel_first_green_disclosure as disclosure
import kernel_measurement as measurement
import kernel_witness_execution as execution
import pytest
import test_read_admission_qualification as qualification
from kernel_bounded_http import BoundedTransportError
from kernel_continuation_journal import ContinuationJournal
from kernel_pilot import ACTIVE_RUNTIME, ParentBudgetExhausted, ParentMeter
from kernel_provider_dialect import HOSTED_PROFILE_ENV, ProviderCapabilities
from kernel_request_diet import RequestTokenMeter
from kernel_request_kind import RequestKindError, bind_primary, require_adapter
from kernel_sse_reply import SseProtocolError, assemble_sse_reply
from kernel_stateframe_framefit5 import FrameFit5Error

ENDPOINT = "http://local/v1/chat/completions"
REPLY = b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Checking."}}]}'
WITNESS_PATH = "tests/_witness/test_W_O1.py"
WITNESS_NODE = f"{WITNESS_PATH}::test_O1"
WITNESS_SOURCE = b"def test_O1():\n    from product import price\n    assert price() == 2\n"
IN_POLICY = (
    "STATEFRAME_SPEC_WITNESSES", "STATEFRAME_WITNESS_EXECUTION", "STATEFRAME_WITNESS_DECOUPLED",
    "STATEFRAME_DECOMP_ATOMS", "STATEFRAME_TESTMAKER", "STATEFRAME_FOCUSED_RED",
)


@pytest.fixture
def attempt(tmp_path, monkeypatch, request):
    profile = Path(__file__).parents[1] / "src/stateframe/profiles/hosted.json"
    settings = json.loads(profile.read_bytes())["switches"]
    for name in IN_POLICY:
        monkeypatch.setenv(name, settings[name])
    assert settings["STATEFRAME_WITNESS_EXECUTION"] == "off" and execution.mode() == "on"
    monkeypatch.setenv("STATEFRAME_TRANSPORT_BACKOFF_S", "0")
    monkeypatch.setattr("kernel_context_capacity._get_json", lambda *args, **kwargs: None)
    monkeypatch.setattr("kernel_bounded_http.request_bytes", _unexpected_send)
    monkeypatch.setattr(
        "kernel_request_source_window.verify_final_source_delivery",
        lambda closure, *args, **kwargs: {
            "status": "COMPLETE", "proof_status": "VERIFIED",
            "workspace_authorization": closure.get("workspace_authorization", {}),
        },
    )
    if getattr(request, "param", None) == "continuation":
        monkeypatch.setattr(qualification, "AuditJournal", ContinuationJournal)
    capture, runtime, body, _, journal, _ = qualification.seal_fixture(
        tmp_path, monkeypatch, task_text="Set price to 2 and keep the current public interfaces."
    )
    root = tmp_path / "project"
    path = root / WITNESS_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(WITNESS_SOURCE)
    product = root / "product.py"
    product.write_text("def price():\n    return 1\n", encoding="utf-8")
    revision = execution._tree_revision(root)
    assert revision.startswith("sha256:")
    state = {"revision": revision, "decomp_atoms": True, "sources": {},
             "receipts": [], "delivered": {}, "regressed": {}}
    rail = {"witness_execution": state}
    execution.register_atom_check(
        rail, atom="O1", node=WITNESS_NODE, source_digest=hashlib.sha256(WITNESS_SOURCE).hexdigest(),
        public_basis="The task requires price 2.", assertion_line=3, witness_id="O1",
    )
    source = execution.atom_checks(rail)["O1"]
    verdict = execution._atom_verdict(
        execution._verdict("O1", WITNESS_NODE, revision, "product_red", 'Expected "two", got "one" for café.'),
        source,
        1,
    )
    state["sources"]["O1"] = source
    state["receipts"] = [asdict(verdict)]
    runtime._blind_witness_state = rail
    monkeypatch.setitem(execution._EXECUTED_ROOTS, id(rail), root)
    assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)
    bind_primary(capture, runtime)
    require_adapter(capture, runtime, body["messages"],
                    gate=lambda record, current, rt: record.validate(current, rt),
                    host_preparer=lambda messages, **kwargs: (messages, {}),
                    adapter="witness-acceptance-fixture")
    return capture, runtime, body, journal, state, product, verdict


def _unexpected_send(*args, **kwargs):
    pytest.fail("The witness test escaped its no-network transport double")


def _events(journal, kind):
    return [row for line in journal.path.read_text().splitlines()
            if (row := json.loads(line))["kind"] == kind]


def _send(case, attempts=1):
    capture, runtime, body, *_ = case
    token = ACTIVE_RUNTIME.set(runtime)
    request = measurement.ACTIVE_REQUEST.set(capture)
    try:
        return capture.send(body, ENDPOINT, "", required=True, transport_attempt_limit=attempts)
    finally:
        measurement.ACTIVE_REQUEST.reset(request)
        ACTIVE_RUNTIME.reset(token)


def test_single_red_exact_accepted_once(attempt, monkeypatch, record_property):
    capture, _, _, journal, state, _, verdict = attempt
    observed = []

    def reply(current, wire, *_args, **_kwargs):
        assert current is capture and wire == capture.qualified_request.wire
        observed.append((wire, deepcopy(state["delivered"])))
        return REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    assert _send(attempt) == json.loads(REPLY)["choices"][0]
    ((wire, inside),) = observed
    accepted, = _events(journal, "response_received")
    submitted, = _events(journal, "request_submitted")
    delivered, = _events(journal, "witness_red_delivered")
    record_property("wire_sha256", hashlib.sha256(wire).hexdigest())
    assert accepted["transport_attempt_id"] == submitted["event_id"]
    assert submitted["payload_hash"] == "sha256:" + hashlib.sha256(wire).hexdigest()
    final = json.loads(wire)
    assert sum('This check fails on the current tree' in str(row.get("content"))
               for row in final["messages"] if row["role"] == "user") == 1
    assert inside == {}
    assert delivered["sequence"] > accepted["sequence"]
    assert delivered["wire_request_id"] == capture.request_id
    assert delivered["transport_attempt_id"] == submitted["event_id"]
    assert delivered["response_event_id"] == accepted["event_id"]
    assert delivered["receipt_id"] == verdict.receipt_id
    assert state["delivered"] == {verdict.receipt_id: capture.request_id}
    assert set(state["pending_repairs"]) == {verdict.receipt_id}


@pytest.mark.parametrize("failure", ["permit", "late-guard"])
def test_before_permit_or_post_journal_guard_no_receipt(attempt, monkeypatch, failure):
    capture, runtime, _, journal, state, _, verdict = attempt
    monkeypatch.setattr(measurement, "_request_bytes_for_capture", _unexpected_send)
    if failure == "permit":
        capture.parent_meter = ParentMeter(attempts=2, steps=None, enforce=True, provider_limit=1, journal=journal)
        capture.parent_meter.admit_provider(permit_id="other-request", optional=False)
        error = ParentBudgetExhausted
    else:
        emit = journal.emit

        def late_change(kind, **fields):
            event = emit(kind, **fields)
            if kind == "request_submitted":
                capture._qualified_request_gate_passed = False
            return event

        monkeypatch.setattr(journal, "emit", late_change)
        error = RequestKindError
    with pytest.raises(error) as denied:
        _send(attempt)
    assert (denied.value.reason if failure == "permit" else denied.value.stop_code) == (
        "provider_cap_exhausted" if failure == "permit" else "primary_gate_binding_missing"
    )
    assert len(_events(journal, "request_submitted")) == int(failure == "late-guard")
    assert not _events(journal, "response_received")
    assert not _events(journal, "witness_red_delivered")
    assert state["delivered"] == {} and not state.get("pending_repairs")
    assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)


def test_same_wire_retry_credits_only_the_winning_attempt(attempt, monkeypatch):
    capture, _, _, journal, state, _, verdict = attempt
    capture.parent_meter = ParentMeter(attempts=2, steps=None, enforce=True, provider_limit=1, journal=journal)
    seen = []

    def twice(_capture, wire, *_args, **_kwargs):
        seen.append((wire, deepcopy(state["delivered"])))
        if len(seen) == 1:
            raise ConnectionResetError("Fixture failed before a response")
        return REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", twice)
    assert _send(attempt, attempts=2) == json.loads(REPLY)["choices"][0]
    first, second = _events(journal, "request_submitted")
    accepted, = _events(journal, "response_received")
    delivered, = _events(journal, "witness_red_delivered")
    assert len(seen) == 2 and seen[0][0] == seen[1][0]
    assert first["provider_permit_id"] == second["provider_permit_id"]
    assert accepted["transport_attempt_id"] == second["event_id"]
    assert state["delivered"] == {verdict.receipt_id: capture.request_id}
    assert all(not credit for _, credit in seen)
    assert delivered["transport_attempt_id"] == second["event_id"]
    assert delivered["response_event_id"] == accepted["event_id"]


@pytest.mark.parametrize("condition", ["no-response", "malformed", "cancel-in-send", "cancel-before-record"])
def test_without_canonical_response_credit_stays_pending(attempt, monkeypatch, condition):
    _, runtime, _, journal, state, _, verdict = attempt
    hits = []

    if condition == "cancel-before-record":
        emit = journal.emit

        def cancel_at_acceptance(kind, **fields):
            if kind == "response_received":
                raise KeyboardInterrupt("Fixture cancelled before durable acceptance")
            return emit(kind, **fields)

        monkeypatch.setattr(journal, "emit", cancel_at_acceptance)

    def reply(_capture, wire, *_args, **_kwargs):
        hits.append(wire)
        if condition == "no-response":
            raise ConnectionResetError("Fixture transport returned no response")
        if condition == "cancel-in-send":
            raise KeyboardInterrupt("Fixture cancelled during send")
        return b'{"choices":[]}' if condition == "malformed" else REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    error = {"no-response": measurement.HarnessTransportError,
             "malformed": measurement.ProviderMalformedResponseError}.get(condition, KeyboardInterrupt)
    with pytest.raises(error):
        _send(attempt)
    assert len(hits) == len(_events(journal, "request_submitted")) == 1
    assert not _events(journal, "response_received") and not _events(journal, "witness_red_delivered")
    assert state["delivered"] == {} and not state.get("pending_repairs")
    assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)


@pytest.mark.parametrize("change", ["product-revision", "source-binding", "receipt", "rail", "response-attempt"])
def test_accepted_response_cannot_settle_stale_or_foreign_evidence(attempt, monkeypatch, change):
    _, runtime, _, journal, state, product, verdict = attempt
    new_state = deepcopy(state)

    def reply(*_args, **_kwargs):
        if change == "product-revision":
            product.write_text("def price():\n    return 2\n", encoding="utf-8")
        elif change == "source-binding":
            execution.register_atom_check(
                runtime._blind_witness_state, atom="O1", node=WITNESS_NODE, source_digest="a" * 64,
                public_basis="The task requires price 2.", assertion_line=3, witness_id="O1",
            )
        elif change == "receipt":
            state["receipts"][0] = {**state["receipts"][0], "receipt_id": "new-receipt"}
        elif change == "rail":
            runtime._blind_witness_state = {"witness_execution": new_state}
        return REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    if change == "response-attempt":
        emit = journal.emit

        def foreign_attempt(kind, **fields):
            if kind == "response_received":
                fields["transport_attempt_id"] = "other-physical-attempt"
            return emit(kind, **fields)

        monkeypatch.setattr(journal, "emit", foreign_attempt)
    assert _send(attempt) == json.loads(REPLY)["choices"][0]
    assert len(_events(journal, "response_received")) == 1
    assert state["delivered"] == new_state["delivered"] == {}
    assert verdict.receipt_id not in state.get("pending_repairs", {})
    assert not _events(journal, "witness_red_delivered")


def test_resume_with_a_durable_response_does_not_credit_a_new_offer(attempt, monkeypatch, tmp_path):
    capture, runtime, body, _, state, product, verdict = attempt
    journal = ContinuationJournal(tmp_path, "witness-resume", {"origin": "test"})
    capture.journal = runtime.journal = journal
    journal.emit("response_received", request_id=capture.request_id, step=capture.step,
                 transport_attempt_id="prior-accepted-attempt", response=json.loads(REPLY))
    assert journal.has_response_received(capture.request_id)
    monkeypatch.setattr(measurement, "_request_bytes_for_capture", _unexpected_send)
    with pytest.raises(measurement.HarnessTransportError, match="ResponseAlreadyReceived"):
        _send((capture, runtime, body, journal, state, product, verdict))
    assert not _events(journal, "request_submitted") and not _events(journal, "witness_red_delivered")
    assert state["delivered"] == {} and not state.get("pending_repairs")
    assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)


@pytest.mark.parametrize("carrier", ["clipped", "assistant", "split", "text-part"])
def test_exact_user_block_requires_accepted_whole_carrier(attempt, monkeypatch, carrier):
    capture, runtime, _, journal, state, _, verdict = attempt
    carry = disclosure.carry_witness_reds
    offers = []

    def project(current, messages, **kwargs):
        reds = carry(current, messages, **kwargs)
        if not reds:
            return reds
        ((red, block),) = reds
        offers.append(block)
        user, = [message for message in messages if message["role"] == "user" and block in message["content"]]
        if carrier == "clipped":
            user["content"] = user["content"].replace(block, block[:-1])
        elif carrier == "assistant":
            user["content"] = user["content"].replace(block, "")
            messages.append({"role": "assistant", "content": block})
        elif carrier == "split":
            at = user["content"].index(block) + len(block) // 2
            user["content"] = [{"type": "text", "text": part} for part in (user["content"][:at], user["content"][at:])]
        else:
            user["content"] = [{"type": "text", "text": user["content"]}]
        assert red == verdict
        return reds

    seen = []

    def reply(_capture, wire, *_args, **_kwargs):
        seen.append(json.loads(wire))
        return REPLY

    monkeypatch.setattr(disclosure, "carry_witness_reds", project)
    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    if carrier == "assistant":
        with pytest.raises(FrameFit5Error, match="frame-only message contract"):
            _send(attempt)
        assert not seen and not _events(journal, "request_submitted")
        assert not _events(journal, "witness_red_delivered") and state["delivered"] == {}
        assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)
        return
    assert _send(attempt) == json.loads(REPLY)["choices"][0]
    final, = seen
    assert offers and len(set(offers)) == 1
    block = offers[0]
    public_parts = [part for row in final["messages"] if row["role"] == "user"
                    for part in disclosure._text_parts(row.get("content"))]
    assert any(block in part for part in public_parts) is (carrier == "text-part")
    assert bool(_events(journal, "witness_red_delivered")) is (carrier == "text-part")
    assert bool(_events(journal, "witness_red_shed")) is (carrier != "text-part")
    if carrier == "text-part":
        assert state["delivered"] == {verdict.receipt_id: capture.request_id}
    else:
        assert execution.pending_product_reds(runtime, scheduled=True) == (verdict,)


def test_witness_execution_off_preserves_a_response_without_credit(attempt, monkeypatch):
    _, _, _, journal, state, _, _ = attempt
    for switch in ("STATEFRAME_DECOMP_ATOMS", "STATEFRAME_WITNESS_DECOUPLED", "STATEFRAME_FOCUSED_RED"):
        monkeypatch.setenv(switch, "off")
    assert execution.mode() == "off"

    def reply(_capture, wire, *_args, **_kwargs):
        assert b"This check fails on the current tree" not in wire
        return REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    assert _send(attempt) == json.loads(REPLY)["choices"][0]
    assert len(_events(journal, "response_received")) == 1
    assert not _events(journal, "witness_red_delivered") and state["delivered"] == {}


@pytest.mark.parametrize("finish", ["complete", "idle-partial", "protocol-partial"])
def test_hosted_stream_credits_only_complete_accepted_reply(attempt, monkeypatch, finish):
    capture, _, _, journal, state, _, verdict = attempt
    monkeypatch.setenv(HOSTED_PROFILE_ENV, "60")
    monkeypatch.setattr("kernel_provider_dialect.capabilities_for", lambda *args, **kwargs:
                        ProviderCapabilities(dialect="openai-strict", slots_status=404))
    data = b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Checking."}}]}\n\n'
    last = b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
    seen = []

    def stream(_capture, wire, *_args, **kwargs):
        assert kwargs["stream"] is True and json.loads(wire)["stream"] is True
        seen.append(wire)
        if finish == "idle-partial":
            raise BoundedTransportError(error_type="StreamIdleGap", http_status=None, relay_error=None,
                                        response_bytes_received=True, partial_usage={"prompt_tokens": 9})
        if finish == "protocol-partial":
            with pytest.raises(SseProtocolError):
                assemble_sse_reply(data)
            raise BoundedTransportError(error_type="SseProtocolError", http_status=None, relay_error=None,
                                        response_bytes_received=True)
        return json.dumps(assemble_sse_reply(data + last)).encode()

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", stream)
    if finish == "complete":
        assert _send(attempt)["finish_reason"] == "length"
        accepted, = _events(journal, "response_received")
        delivered, = _events(journal, "witness_red_delivered")
        assert delivered["transport_attempt_id"] == accepted["transport_attempt_id"]
        assert state["delivered"] == {verdict.receipt_id: capture.request_id}
    else:
        with pytest.raises(measurement.HarnessTransportError):
            _send(attempt)
        assert not _events(journal, "response_received") and not _events(journal, "witness_red_delivered")
        assert state["delivered"] == {} and not state.get("pending_repairs")
    assert len(seen) == 1


@pytest.mark.parametrize("retained", [False, True], ids=["clipped-on-refit", "intact-on-refit"])
def test_capacity_refit_credits_only_answering_bytes(attempt, monkeypatch, retained):
    capture, runtime, _, journal, state, _, verdict = attempt
    runtime._request_token_meter = RequestTokenMeter(tokenizer=lambda text: max(1, len(text) // 4))
    carry = disclosure.carry_witness_reds
    wires = []
    blocks = []

    def reserve(current, messages, **kwargs):
        reds = carry(current, messages, **kwargs)
        if not reds:
            return reds
        ((_, block),) = reds
        blocks.append(block)
        row, = [message for message in messages if message["role"] == "user" and block in message["content"]]
        if not wires:
            row["content"] += "\n" + "Budget fixture padding. " * 220
        elif not retained:
            row["content"] = row["content"].replace(block, block[:-1])
        return reds

    def provider(_capture, wire, *_args, **_kwargs):
        wires.append(wire)
        if len(wires) == 1:
            raise BoundedTransportError(error_type="HTTPError", http_status=400, relay_error=None,
                server_error='{"error":{"code":"context_length_exceeded",'
                             '"message":"maximum context length is 32768 tokens"}}')
        return REPLY

    monkeypatch.setattr(disclosure, "carry_witness_reds", reserve)
    monkeypatch.setattr(measurement, "_request_bytes_for_capture", provider)
    assert _send(attempt, attempts=2) == json.loads(REPLY)["choices"][0]
    before, after = wires
    assert len(after) < len(before) and after == capture.qualified_request.wire
    assert len(set(blocks)) == 1
    block_bytes = json.dumps(blocks[0])[1:-1].encode()
    assert block_bytes in before
    assert (block_bytes in after) is retained
    first, second = _events(journal, "request_submitted")
    assert first["payload_hash"] != second["payload_hash"]
    accepted, = _events(journal, "response_received")
    assert accepted["transport_attempt_id"] == second["event_id"]
    if retained:
        delivered, = _events(journal, "witness_red_delivered")
        assert delivered["transport_attempt_id"] == second["event_id"]
        assert state["delivered"] == {verdict.receipt_id: capture.request_id}
    else:
        assert not _events(journal, "witness_red_delivered")
        assert state["delivered"] == {} and not state.get("pending_repairs")


@pytest.mark.host_sandbox
@pytest.mark.parametrize("attempt", ["continuation"], indirect=True)
def test_a_real_executed_red_reaches_durable_accepted_response(attempt, monkeypatch):
    capture, runtime, _, journal, _, product, _ = attempt
    rail = runtime._blind_witness_state
    binding = execution.atom_checks(rail)["O1"]
    rail["blind_witnesses"] = {"O1": {
        "decomp_atom": "O1", "path": binding["path"], "sha256": binding["sha256"],
        "status": "authored", "source": WITNESS_SOURCE.decode(),
    }}
    rail.pop("witness_execution")
    verdict, = execution.execute_current(product.parent, rail, journal)
    assert (verdict.node_id, verdict.outcome) == (WITNESS_NODE, "product_red"), verdict
    assert "assert 1 == 2" in verdict.observation
    state = rail["witness_execution"]

    def reply(_capture, wire, *_args, **_kwargs):
        assert b"assert 1 == 2" in wire
        assert state["delivered"] == {}
        return REPLY

    monkeypatch.setattr(measurement, "_request_bytes_for_capture", reply)
    assert _send(attempt) == json.loads(REPLY)["choices"][0]
    assert journal.has_response_received(capture.request_id)
    delivered, = _events(journal, "witness_red_delivered")
    accepted, = _events(journal, "response_received")
    assert delivered["response_event_id"] == accepted["event_id"]
    assert delivered["record_hash"] and accepted["record_hash"]
    assert state["delivered"] == {verdict.receipt_id: capture.request_id}
