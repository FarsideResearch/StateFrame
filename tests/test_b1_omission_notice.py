"""Reduced-output fitting keeps live read debt actionable."""
from __future__ import annotations

import hashlib
import json
import time

import pytest

from stateframe.scripted_endpoint import Script, serve

from test_hero_fail_open import MIGRATION, _exchange, _read, _request, replay
from test_hero_reduced_output_reserve import _hero_size, _required_files


hero_replay = replay


@pytest.mark.parametrize("pressure", ["reduced-output", "reduced-paged", "omit-older-context"])
def test_sync_reduced_output_fit_preserves_read_debt_and_dispatches_once(
        hero_replay, monkeypatch, pressure):
    from kernel_measurement import _request_bytes_for_capture
    from kernel_source_delivery import deliver_source
    from kernel_working_set_live import prepare_live
    from kernel_working_set_omission import NOTICE
    from kernel_working_set_prepare import Measurement
    from kernel_working_set_proof import verify_certificate
    from kernel_working_set_state import observe_response, observe_submission, state_for

    size = _hero_size(monkeypatch)
    _prepare, runtime, capture, events = hero_replay
    _required_files(runtime)

    source_path = "sync/remote_store.py"
    source_text = "class RemoteStore:\n    pass\n"
    if pressure == "reduced-paged":
        source_text += "# " + "Ω" * 180 + "\n"
    source_file = runtime.owner.root / source_path
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_file.write_text(source_text, encoding="utf-8")

    body = _request(MIGRATION, 19, output=35_958)
    read_call, read_reply = _read(
        runtime, body, {"path": source_path}, "b1om-sync-read",
    )
    body = _exchange(body, [read_call], [read_reply])
    active_before = state_for(runtime).active_obligations()
    assert active_before
    active_ids = {entry.obligation_id for entry in active_before}
    events.clear()

    def measure(wire):
        measured_body = json.loads(wire)
        if all(row.get("role") in {"system", "developer"}
               for row in measured_body["messages"]):
            prompt = 1_000
        elif pressure == "reduced-output":
            prompt = 28_554
        elif pressure == "reduced-paged":
            # The standing context leaves 32 single-token glyphs for this read.
            added = sum((row.get("content") or "").count("Ω") for row in measured_body["messages"])
            prompt = size.context_tokens - size.minimum_output_tokens - size.safety_tokens - 32 + added
        else:
            prompt = 17_000 + len(wire) // 4
        return Measurement(prompt, prompt, "tokenize", "scripted-sync-tokenizer")

    monkeypatch.setattr("kernel_working_set_live.live_measure", lambda _meter: measure)
    _fitted_body, prepared = prepare_live(
        capture, runtime, body, dialect="llama.cpp", reasoning_mode="on",
    )
    wire_body = json.loads(prepared.wire)

    certificate = capture._working_set_certificate
    assert verify_certificate(prepared.wire, certificate)
    assignment = dict(certificate.assignment)
    witness, = [w for w in certificate.witnesses if w.receipt_identity.path == source_path]
    assert set(witness.obligation_ids) == active_ids
    raw = source_text.encode()
    assert witness.receipt_identity.revision == "sha256:" + hashlib.sha256(raw).hexdigest()
    tool_reply = wire_body["messages"][witness.message_index]
    assert tool_reply["role"] == "tool"
    assert tool_reply["tool_call_id"] == read_call["id"]
    assert witness.payload_start is not None and witness.payload_end is not None
    delivered = tool_reply["content"].encode()[witness.payload_start:witness.payload_end]
    reduced = [v for kind, v in events if kind == "output_reserve_reduced"]
    assert size.minimum_output_tokens <= wire_body["max_tokens"] <= 35_958
    notice = any(NOTICE in str(message.get("content") or "") for message in wire_body["messages"])
    if pressure in {"reduced-output", "reduced-paged"}:
        reduction, = reduced
        assert reduction["expected_prompt_limit"] == 28_512
        assert reduction["prompt_tokens"] == measure(prepared.wire).prompt_tokens
        assert reduction["prompt_limit"] == size.context_tokens - size.minimum_output_tokens - size.safety_tokens
        assert reduction["output_tokens"] == wire_body["max_tokens"]
    if pressure == "reduced-paged":
        assert witness.mode == "DEGRADED"
        assert 0 < len(delivered) < len(raw) and raw.startswith(delivered)
        assert notice and certificate.snapshot.omission_notice
        omitted, = [v for kind, v in events if kind == "working_set_omission"]
        slot, = [entry for entry in omitted["slots"] if entry.get("path") == source_path]
        assert (slot["original_bytes"], slot["retained_bytes"]) == (len(raw), len(delivered))
        read_args = json.loads(witness.recovery_arguments)
        assert read_args["path"] == source_path
        assert read_args["cursor"] in tool_reply["content"]
        remaining = deliver_source(raw, source_path, 0, args=read_args)
        assert delivered + remaining.content.encode() == raw
        stale = deliver_source(raw + b"# changed", source_path, 0, args=read_args)
        assert stale.result_class == "READ_CURSOR_STALE" and stale.content == ""
    elif pressure == "reduced-output":
        assert witness.mode == "FULL" and delivered == raw
        assert reduction["prompt_tokens"] == 28_554 and wire_body["max_tokens"] == 35_958
        assert not notice and not certificate.snapshot.omission_notice
    else:
        assert wire_body["max_tokens"] == 35_958
        assert not reduced
        assert witness.mode == "FULL" and delivered == raw
        assert notice and certificate.snapshot.omission_notice
        omitted, = [v for kind, v in events if kind == "working_set_omission"]
        assert omitted["request_id"] == capture.request_id
        assert omitted["body_sha256"] == certificate.body_sha256
        omitted_sizes = {slot["original_bytes"] for slot in omitted["slots"]
                         if slot["kind"] == "message" and slot["retained_bytes"] == 0}
        for path in ("migration/codec.py", "migration/repository.py"):
            prior, = [row for row in body["messages"]
                      if str(row.get("content") or "").startswith(f"[read page] path={path} ")]
            assert len(json.dumps(prior).encode()) in omitted_sizes
            assert all(prior["content"] not in str(row.get("content") or "")
                       for row in wire_body["messages"])

    task_sources = [slot for slot in certificate.snapshot.sources if slot.kind == "task_source"]
    assert {slot.identity.path for slot in task_sources} >= {
        "migration/store.py", "tests/visible/test_migration.py",
    }
    assert all(assignment[slot.key] == "FULL" for slot in task_sources)

    script = Script({"model": wire_body["model"], "steps": [{
        "tool": "str_replace",
        "arguments": {
            "path": "migration/store.py",
            "old_str": "    pass\n",
            "new_str": "    def load(self):\n        return None\n",
        },
    }]})
    sent = runtime.journal.emit(
        "request_submitted", request_id=capture.request_id, transport_attempt=1,
    )
    observe_submission(runtime, capture, prepared.wire, transport_attempt_id=sent["event_id"])
    with serve(script) as server:
        raw_response = _request_bytes_for_capture(
            capture, prepared.wire,
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions", "",
            deadline=time.monotonic() + 20, socket_timeout=5,
        )
    response = json.loads(raw_response)
    script.assert_consumed()
    assert script.requests == [wire_body]
    model_call, = response["choices"][0]["message"]["tool_calls"]
    assert model_call["function"]["name"] == "str_replace"

    received = runtime.journal.emit(
        "response_received", request_id=capture.request_id,
        transport_attempt_id=sent["event_id"],
    )
    observe_response(
        runtime, capture, disposition="accepted", response_id=received["event_id"],
        transport_attempt_id=sent["event_id"],
    )
    from kernel_completion_owner import dispatch_tool_call
    from kernel_jq_finish import validated_str_replace

    arguments = json.loads(model_call["function"]["arguments"])
    action = dispatch_tool_call(wire_body["tools"], model_call["function"]["name"], arguments)
    result = validated_str_replace(
        runtime.owner.root / action.arguments["path"], action.arguments["old_str"],
        action.arguments["new_str"], root=runtime.owner.root, journal=runtime.journal,
    )
    assert " applied." in result
    after = state_for(runtime).active_obligations()
    assert {entry.obligation_id for entry in after} == active_ids
    assert {entry.previous_mode for entry in after} == ({"D"} if pressure == "reduced-paged" else {"F"})
    assert not [kind for kind, _fields in events if kind == "boundary_failure"]
