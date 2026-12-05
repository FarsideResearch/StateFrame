"""Provenance contracts for extracted spec obligations."""
from __future__ import annotations

import contextvars
import hashlib
import json
from types import SimpleNamespace

import pytest

from stateframe.engine import kernel_spec_obligations as spec
from stateframe.engine import kernel_checkpoint as checkpoint
from stateframe.engine import kernel_stateframe_resume as resume


class Journal:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, kind: str, **fields: object) -> None:
        self.events.append((kind, fields))


def _row(
    *,
    clause: str = "1",
    quote: str = "The service must retain the receipt.",
    kind: str = "persistence",
) -> dict[str, object]:
    return {
        "id": "O1",
        "clause": clause,
        "obligation": "The service must retain the receipt.",
        "check": "Assert that the receipt survives a reload.",
        "depends_on": [],
        "files": [],
        "source": {"quote": quote, "clause": clause},
        "why": "Losing the receipt breaks recovery.",
        "kind": kind,
    }


def _extract(task_text: str, payload: dict[str, object], journal: Journal):
    return spec.extract_spec_obligations(
        task_text,
        call=lambda _prompt, _max_tokens: json.dumps([payload]),
        window=4096,
        cap=512,
        journal=journal,
    )


def test_non_substring_quote_falls_back_to_clause_source_and_is_journaled() -> None:
    task = "1. The service must retain the receipt."
    journal = Journal()

    result = _extract(task, _row(quote="The service may discard the receipt."), journal)

    expected_quote = "The service must retain the receipt."
    start = task.index(expected_quote)
    assert result[0].source == {
        "quote": expected_quote,
        "clause": "1",
        "start": start,
        "end": start + len(expected_quote),
    }
    notes = journal.events[-1][1]["source_notes"]
    assert any("O1" in str(note) and "quote" in str(note).lower() for note in notes)


def test_invalid_quote_without_numbered_clause_does_not_use_unrelated_sentence() -> None:
    task = "This API returns JSON. Requests with an expired key must receive HTTP 401."
    journal = Journal()
    payload = _row(
        clause="intro",
        quote="Expired API keys are rejected with HTTP 401.",
        kind="error",
    )
    payload["obligation"] = "Expired-key requests are rejected with status 401."
    payload["check"] = "Assert an expired key receives HTTP 401."

    result = _extract(task, payload, journal)

    assert result[0].source is None
    notes = journal.events[-1][1]["source_notes"]
    assert any("O1" in str(note) and "no exact task-text fallback" in str(note) for note in notes)


def test_valid_quote_offsets_are_character_offsets_at_first_exact_match() -> None:
    task = "🌊 Keep the value unchanged. Then keep the value unchanged."
    journal = Journal()
    quote = "Keep the value unchanged."

    result = _extract(task, _row(clause="intro", quote=quote), journal)

    start = task.index(quote)
    assert result[0].source == {
        "quote": quote,
        "clause": "intro",
        "start": start,
        "end": start + len(quote),
    }
    assert spec.validate_quote(task, quote) == (start, start + len(quote))


def test_kind_is_limited_to_the_supported_enum() -> None:
    allowed = {
        "behavior", "error", "atomicity", "idempotency", "concurrency",
        "time", "persistence", "validation", "compat", "api",
    }

    for kind in allowed:
        assert spec.SpecObligation("O1", "1", "Do the thing.", "Check it.", kind=kind).kind == kind
    with pytest.raises(ValueError, match="kind"):
        spec.SpecObligation("O1", "1", "Do the thing.", "Check it.", kind="security")


def test_spec_record_hash_survives_state_json_round_trip() -> None:
    record = spec.spec_record("🌊 1. Preserve the receipt.\n")
    restored = json.loads(json.dumps(record, ensure_ascii=False))

    assert spec.verify_spec_record(restored)
    assert restored == record
    restored["text"] += " Changed."
    assert not spec.verify_spec_record(restored)


@pytest.mark.parametrize("tamper", [False, True], ids=["intact", "changed-spec-text"])
def test_extracted_spec_is_stored_and_verified_by_checkpoint_resume(
    tmp_path, monkeypatch, tamper,
) -> None:
    task = "🌊 Context.\n1. The service must retain the receipt.\n"
    frame = SimpleNamespace(f_code=(lambda: None).__code__, f_locals={"run_state": {}})
    run_state = frame.f_locals["run_state"]
    journal = Journal()
    rows = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps([_row()]),
        window=4096,
        cap=512,
        journal=journal,
        state=run_state,
    )
    extracted = run_state[spec.STATE_KEY]
    digest = hashlib.sha256(task.encode("utf-8")).hexdigest()
    assert extracted.to_state()["spec"] == {"sha256": digest, "text": task}

    monkeypatch.setenv("STATEFRAME_CHECKPOINT_LEGACY_DIRECT_ENGINE", "1")
    monkeypatch.setenv(checkpoint.KEEP_ENV, "2")
    monkeypatch.setattr(checkpoint, "_STATE", {
        "setup": {"code": frame.f_code, "line": 0, "funcs": frozenset()},
    })
    monkeypatch.setattr(checkpoint, "_is_state_module", lambda *_args: False)
    monkeypatch.setattr(checkpoint, "_context_items", lambda: [])
    monkeypatch.setattr(checkpoint.contextvars, "copy_context", contextvars.Context)
    monkeypatch.setattr(checkpoint, "install_continuous_clock", lambda _saved: None)
    monkeypatch.setattr(checkpoint, "_SIGNING_KEY", [b"test-spec-checkpoint-signing-key-0123456789"])
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    if tamper:
        # Save an authenticated checkpoint whose inner record has inconsistent provenance.
        bad_state = extracted.to_state()
        bad_state["spec"]["text"] = task + "Changed after extraction."
        monkeypatch.setattr(type(extracted), "to_state", lambda _self: bad_state)
    saved = checkpoint.save(frame, 1, run_dir)
    frame.f_locals["run_state"] = {}

    if tamper:
        with pytest.raises(ValueError, match="spec record.*SHA-256"):
            checkpoint.restore(frame, saved, run_dir)
        assert frame.f_locals["run_state"] == {}
        return

    checkpoint.restore(frame, saved, run_dir)
    resumed_state = frame.f_locals["run_state"]
    resumed = resumed_state[spec.STATE_KEY]
    assert resumed is not extracted
    assert resumed.to_state() == extracted.to_state()
    assert resumed.obligations == rows
    assert spec.extract_spec_obligations(
        task,
        call=lambda *_args: pytest.fail("resumed spec unexpectedly re-ran extraction"),
        window=4096,
        cap=512,
        journal=journal,
        state=resumed_state,
    ) == rows
    assert len(journal.events) == 1


def test_old_obligation_dict_loads_with_provenance_defaults() -> None:
    old = {
        "id": "O3",
        "clause": "2",
        "obligation": "Keep the value.",
        "check": "Assert it is retained.",
        "depends_on": ["O1"],
        "files": ["src/value.py"],
    }

    restored = spec.SpecObligation.from_dict(old)

    assert restored.source is None
    assert restored.why == ""
    assert restored.kind == "behavior"
    assert spec.SpecObligation.from_dict(restored.to_dict()) == restored


def test_spec_hash_and_ledger_source_survive_true_resume_owner_restore(tmp_path) -> None:
    from stateframe.engine.kernel_obligation_ledger import Ledger

    task = "1. Keep the public value stable."
    quote = "Keep the public value stable."
    extraction_state: dict[str, object] = {}
    journal = Journal()
    rows = spec.extract_spec_obligations(
        task,
        call=lambda _prompt, _max_tokens: json.dumps([{
            "id": "O1", "clause": "1", "obligation": quote,
            "check": "assert the public value", "depends_on": [], "files": [],
            "source": {"quote": quote, "clause": "1"},
            "why": "Callers depend on it.", "kind": "compat",
        }]),
        window=4096, cap=512, journal=journal, state=extraction_state,
    )
    extracted_state = extraction_state[spec.STATE_KEY]
    ledger = Ledger(obligations=rows, spec_text=task)
    runtime = SimpleNamespace(
        stateframe_spec_obligations_mode="on",
        spec_obligations=ledger,
        _spec_obligation_extraction_state={spec.STATE_KEY: extracted_state.to_state()},
    )
    manifest = resume.capture_owner_restore(runtime)

    restored = SimpleNamespace(stateframe_spec_obligations_mode="on")
    resume.restore_owner_state(restored, resume.validate_owner_restore(manifest))
    spec_record = restored._spec_obligation_extraction_state[spec.STATE_KEY]

    assert spec_record.to_state()["spec"] == spec.spec_record(task)
    assert restored.spec_obligations.apply({"op": "source", "id": "O1"})["clause"] == (
        "1. Keep the public value stable.")


def test_prompt_requests_provenance_fields() -> None:
    journal = Journal()
    prompts: list[str] = []

    spec.extract_spec_obligations(
        "1. Preserve the receipt.",
        call=lambda prompt, _max_tokens: (prompts.append(prompt), json.dumps([_row()]))[1],
        window=4096,
        cap=512,
        journal=journal,
    )

    assert prompts
    assert '"source"' in prompts[0]
    assert '"why"' in prompts[0]
    assert '"kind"' in prompts[0]


def test_public_witness_checkpoint_preserves_original_task_and_pending_work(tmp_path, monkeypatch):
    from stateframe.engine import kernel_blind_witness as witness
    from stateframe.engine.kernel_obligation_ledger import Ledger
    from stateframe.engine.probes import react_repair

    task = "1. The service must retain the receipt."
    extracted = {}
    rows = spec.extract_spec_obligations(
        task, call=lambda *_: json.dumps([_row()]), window=4096, cap=512,
        journal=Journal(), state=extracted)
    runtime = SimpleNamespace(
        stateframe_spec_obligations_mode="on", spec_obligations=Ledger(obligations=rows, spec_text=task),
        _spec_obligation_extraction_state=extracted, journal=None)
    state, _ = react_repair._enroll_blind_witnesses(
        runtime, [row.to_dict() for row in rows], tmp_path, task, resuming=False)
    manifest = resume.validate_owner_restore(resume.capture_owner_restore(runtime))
    restored = SimpleNamespace(stateframe_spec_obligations_mode="on", journal=None)
    resume.restore_owner_state(restored, manifest)
    state_again, _ = react_repair._enroll_blind_witnesses(
        restored, [], tmp_path, task, resuming=True)
    assert state_again == state and state_again is not state
    assert witness.pending_witness_ids(state_again["author_schedule"], spec_text=task) == ["O1"]

    with pytest.raises(ValueError, match="task identity"):
        react_repair._enroll_blind_witnesses(restored, [], tmp_path, task + " changed", resuming=True)
    manifest["owners"][resume.WITNESS_OWNER]["source"] = "owner"
    with pytest.raises(resume.ResumeError, match="malformed"):
        resume.restore_owner_state(SimpleNamespace(stateframe_spec_obligations_mode="on"), manifest)
    manifest["owners"][resume.WITNESS_OWNER]["source"] = "_blind_witness_state"
    manifest["owners"][resume.WITNESS_OWNER]["state"]["author_schedule"]["api_signatures"] += "changed"
    with pytest.raises(resume.ResumeError, match="failed validation"):
        resume.restore_owner_state(SimpleNamespace(stateframe_spec_obligations_mode="on"), manifest)


@pytest.mark.parametrize("parallelism", [1, 3])
def test_solver_gets_a_turn_between_public_author_waves(tmp_path, monkeypatch, parallelism):
    from stateframe.engine.probes import react_repair
    from stateframe.engine import kernel_blind_witness as witness

    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESS_PARALLEL", str(parallelism))
    group_count = parallelism + 1
    task = "\n".join(f"{i}. Preserve value {i}." for i in range(1, group_count + 1))
    rows = [dict(_row(clause=str(i)), id=f"O{i}") for i in range(1, group_count + 1)]
    state, journal = react_repair._enroll_blind_witnesses(
        SimpleNamespace(journal=None), rows, tmp_path, task, resuming=False)
    calls = []
    def author(choice, prompt, max_tokens, **kwargs):
        calls.append(prompt)
        return "from public import load\n\ndef test_receipt():\n    assert load() == 3\n"
    monkeypatch.setattr(react_repair, "_blind_witness_author_side_call", author)
    opts = dict(spec_text=task, root=tmp_path, choice=None, window=4096, cap=512)
    react_repair._advance_blind_witness_authoring(state, journal, step=1, **opts)
    assert witness.pending_witness_ids(state["author_schedule"]) == [f"O{group_count}"]
    react_repair._advance_blind_witness_authoring(state, journal, step=1, **opts)
    assert len(calls) == parallelism
    react_repair._advance_blind_witness_authoring(state, journal, step=2, **opts)
    assert len(calls) == group_count
    assert witness.pending_witness_ids(state["author_schedule"]) == []


def test_restored_legacy_witness_state_does_not_scan_edited_product(tmp_path):
    from stateframe.engine.probes import react_repair

    legacy = {"spec_obligations": {"obligations": [{"id": "O1"}]}}
    restored = SimpleNamespace(journal=None, _blind_witness_state=legacy)
    state, _ = react_repair._enroll_blind_witnesses(restored, [], tmp_path, "public", resuming=True)
    assert state is legacy and "author_schedule" not in legacy
    with pytest.raises(ValueError, match="missing public witness state"):
        react_repair._enroll_blind_witnesses(
            SimpleNamespace(journal=None), [], tmp_path, "public", resuming=True)


@pytest.mark.parametrize("queued", [False, True])
def test_scheduled_witness_writes_follow_action_closure(tmp_path, queued):
    from stateframe.engine.kernel_blind_witness import (
        prepare_witness_authoring_schedule,
    )
    from stateframe.engine.probes import react_repair

    brief = "1. Preserve the amount.\n2. Record the timestamp."
    rows = [dict(_row(clause=str(i)), id=f"O{i}") for i in (1, 2)]
    schedule = prepare_witness_authoring_schedule(rows, spec_text=brief, repo_root=tmp_path, journal=Journal())
    state = {"author_schedule": schedule}
    events = []
    messages = [{"role": "tool", "content": "file_create REFUSED: target exists"}]
    ledger = SimpleNamespace(pending={"tool": "file_create"})

    def close_step(transcript):
        assert transcript is messages
        events.append("closed")
        ledger.pending = None

    def binding():
        assert ledger.pending is None
        events.append("bound")
        return {"product_revision": "same", "test_harness_revision": "before-witness"}

    runtime = SimpleNamespace(step_ledger=ledger, close_step=close_step, binding=binding)
    batch = SimpleNamespace(pending=["file_create"] if queued else [], inflight=object())
    before = react_repair._start_blind_witness_wave(
        runtime, state, step=2, spec_text=brief, native_batch=batch, messages=messages)
    if queued:
        assert before is None and events == []
    else:
        assert before["test_harness_revision"] == "before-witness"
        assert events == ["closed", "bound"]
        state["last_author_step"] = 2
        assert react_repair._start_blind_witness_wave(
            runtime, state, step=2, spec_text=brief, native_batch=batch, messages=messages) is None
        assert events == ["closed", "bound"]
