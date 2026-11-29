"""Rank 2 shrinks duplicate envelope fields while preserving source authority."""
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

import kernel_stateframe_framefit5 as framefit
import kernel_unit_policy
import kernel_working_set_prepare as prepare
from kernel_cache_layout_view import semantic_messages
from kernel_frame_allocation_validation import template_environment, validate_allocation_authority
from kernel_frame_optional_allocation import identity
from kernel_live_projection import LiveProjection
from kernel_request_budget import ENDPOINT_PROMPT_TOKEN_BUDGET, HARD_MAX_REQUEST_BYTES
from kernel_source_delivery import deliver_source, normalize_read_request
from kernel_stateframe_action_ledger import _read_fact
from kernel_stateframe_capacity import ledger_ids
from kernel_working_set_allocator import DEFERRED, FULL
from kernel_working_set_live import read_admission_slot
from kernel_working_set_proof import verify_certificate
from kernel_working_set_reclaim import project_duplicate_envelope
from kernel_working_set_render import render_assignment
from kernel_working_set_stop import ReasonCode
from test_parallel_child_scope import _planted_unit
from test_working_set_prepare import snapshot, source


_TASK = 'Guard "quoted" values and preserve Unicode λ.\n\n' + "Keep whitespace. " * 128
_UNIQUE = "Preserve the original error status."
_STATE_PREFIX = "[StateFrame]\n"


def _rank_one(layout, *, clause="", owned=True, wrapped=False, bind_ticket=True,
              mode=FULL, history=True, legacy_read=False, live_objective=False,
              read_call_ids=(), overage=1_674, path="target.py"):
    request = normalize_read_request({"path": path, "start_line": 1, "end_line": 1})
    page = deliver_source('value = "λ"\n'.encode(), path, 1, args=request)
    slot = read_admission_slot(page, path=path, arguments=request.arguments, ordinal=1)
    read = replace(slot, key="target", capture_ids=("target-capture",),
                   state="DUE" if mode == FULL else "RESIDENT")
    other = source("sibling", ordinal=2)
    ident = read.identity
    receipt = {
        "kind": "read", "call_ids": ["primary"], "path": ident.path,
        "revision": ident.revision, "content_sha256": ident.payload_sha256,
        "lines": {"start": ident.first_line, "end": ident.last_line, "total": 1},
        "byte_start": ident.byte_start, "byte_end": ident.byte_end,
    }
    changed_revision = {**receipt, "revision": "sha256:" + "2" * 64}
    changed_interval = {**receipt, "byte_start": ident.byte_start + 1, "byte_end": ident.byte_end + 1}
    if legacy_read:
        del receipt["byte_start"], receipt["byte_end"]
    changed_digest = {**receipt, "content_sha256": "f" * 64}
    new_call = {**receipt, "call_ids": ["unique-call"], "range_delivery": "same_request"}
    task = "Task: " + _TASK
    if wrapped:
        task += '\n\nentry_point: {"function": "", "path": "target.py"}.'
    objective = {"public_requirements": _TASK + clause, "constraint": _UNIQUE}
    if live_objective:
        binding = {key: "revision" for key in (
            "product_revision", "test_harness_revision", "environment_revision",
        )}
        projection = LiveProjection(task_id="task", symbol="", path=path, brief=task + clause,
                                    selectors=[], binding={**binding, "harness_files": {}})
        objective = {**projection.frame["objective"], "constraint": _UNIQUE}
    primary_receipt = {"receipt_id": "primary", "workspace_revision": "observed"}
    if read_call_ids:
        read = replace(read, capture_ids=tuple(f"capture-{i}" for i in range(len(read_call_ids))))
        reads = [_read_fact(request.arguments, read.page, call_id)[0] for call_id in read_call_ids]
        primary_receipts = [{**primary_receipt, "receipt_id": call_id} for call_id in read_call_ids]
    else:
        reads = ([receipt, changed_revision, changed_interval, changed_digest, new_call,
                  receipt, changed_revision, changed_interval, changed_digest] if history else [receipt])
        primary_receipts = [primary_receipt]
    frame = {
        "schema": "stateframe-framefit5/1",
        "mode": "FRAME_ONLY",
        "task": {"source": "original_task_message", "sha256": sha256(task.encode()).hexdigest(),
                 "ticket_sha256": sha256(_TASK.encode()).hexdigest() if bind_ticket else None},
        "owner_protocol": {
            "continuation_limits": "[CONTINUATION LIMITS | stateframe-continuation-limits/1] remaining=2",
        },
        "read_facts": [{"path": ident.path, "read_revision": ident.revision,
                        "current_revision": ident.revision, "receipts": primary_receipts,
                        "lines": receipt["lines"]}],
        "action_ledger": {"reads": reads, "edits": [], "unclassified_actions": []},
    }
    state = _STATE_PREFIX + json.dumps({"state": {"framefit5": frame, "objective": objective}})
    opaque = json.dumps({"state": {"objective": {"public_requirements": _TASK}}})
    if layout == "plain":
        opaque = _STATE_PREFIX + opaque
    body = {
        "model": "local", "max_tokens": 100,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": task}, {"role": "user", "content": state},
            {"role": "user", "content": opaque},
            {"role": "assistant", "tool_calls": [{"id": "primary", "type": "function",
                "function": {"name": "read",
                             "arguments": json.dumps({"path": path}, separators=(",", ":"))}}]},
            {"role": "tool", "tool_call_id": "primary", "content": read.page},
            {"role": "user", "content": "[WIRE VOLATILE TAIL]"},
        ],
        "tools": [{"type": "function", "function": {"name": "read", "description": "",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
    }
    snap = replace(snapshot(read, other, layouts=(layout,), insertion_index=3,
                           current_revisions=((ident.path, ident.revision),)),
                   fixed_body=json.dumps(body).encode(),
                   truth_message_indexes=(2, 6) if owned else (6,))
    modes = {read.key: mode, other.key: DEFERRED}
    original = render_assignment(snap, modes, layout)
    cap = len(original.wire) - overage
    return render_assignment(replace(snap, byte_cap=cap), modes, layout)


def _semantic(wire):
    body = json.loads(wire)
    messages = semantic_messages(body["messages"])
    state = json.loads(messages[2]["content"].removeprefix(_STATE_PREFIX))["state"]
    return body, messages, state


@pytest.mark.parametrize("layout", ["plain", "final_cache", "stable_first"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_duplicate_only_projection_preserves_pages_and_unique_requirements(layout, wrapped, monkeypatch):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "off")
    original = _rank_one(layout, wrapped=wrapped, history=False)
    release = prepare.prepare_candidate(original.certificate.snapshot)
    assert isinstance(release, prepare.Blocked)
    assert release.reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED
    assert release.floor_bytes > release.cap

    projected = project_duplicate_envelope(original)
    assert projected is not None
    assert len(projected.wire) <= original.certificate.snapshot.byte_cap < len(original.wire)
    assert verify_certificate(projected.wire, projected.certificate)
    assert projected.certificate.snapshot.sources == original.certificate.snapshot.sources
    assert projected.certificate.assignment == original.certificate.assignment
    assert projected.certificate.layout == layout
    assert projected.certificate.witnesses == original.certificate.witnesses
    assert dict(projected.certificate.assignment) == {"target": "FULL", "sibling": "DEFERRED"}
    assert sum(dict(projected.section_breakdown).values()) == len(projected.wire)

    before, before_messages, before_state = _semantic(original.wire)
    after, after_messages, after_state = _semantic(projected.wire)
    assert before["tools"] == after["tools"]
    assert before_messages[:2] == after_messages[:2]
    assert before_messages[3:] == after_messages[3:]
    assert after_state["objective"] == {"constraint": _UNIQUE}
    before_frame, after_frame = before_state["framefit5"], after_state["framefit5"]
    assert before_frame["read_facts"] == after_frame["read_facts"]
    before_ledger, after_ledger = before_frame["action_ledger"], after_frame["action_ledger"]
    assert after_ledger == before_ledger
    assert ledger_ids(after_ledger) == {"primary"}

    different = _rank_one(layout, clause=" Use integer arithmetic.", wrapped=wrapped, history=False)
    assert project_duplicate_envelope(different) is None


@pytest.mark.parametrize("literal_marker", [False, True], ids=["duplicate-ticket", "literal-requirement"])
def test_source_first_task_reference_requires_proven_original(literal_marker):
    from kernel_stateframe_message_layout import TASK_MESSAGE_REFERENCE

    candidate = _rank_one("plain", history=False)
    snap = candidate.certificate.snapshot
    fixed = json.loads(snap.fixed_body)
    if literal_marker:
        frame = json.loads(fixed["messages"][2]["content"].removeprefix(_STATE_PREFIX))
        frame["state"]["objective"]["public_requirements"] = TASK_MESSAGE_REFERENCE
        fixed["messages"][2]["content"] = _STATE_PREFIX + json.dumps(frame)
    snap = replace(snap, fixed_body=json.dumps(fixed).encode(), source_first=True)
    original = prepare.render_fixed_assignment(snap, assignment=candidate.certificate.assignment,
                                               layout=candidate.certificate.layout)
    assert _semantic(original.wire)[2]["objective"]["public_requirements"] == TASK_MESSAGE_REFERENCE
    projected = project_duplicate_envelope(original)
    if literal_marker:
        assert projected is None
    else:
        assert projected is not None and verify_certificate(projected.wire, projected.certificate)
        assert "public_requirements" not in _semantic(projected.wire)[2]["objective"]
        assert _semantic(projected.wire)[2]["objective"] == {"constraint": _UNIQUE}


def test_read_duplicates_require_a_carried_exact_capture():
    original = _rank_one("plain", clause=" Use integer arithmetic.", mode=DEFERRED)
    assert project_duplicate_envelope(original) is None


@pytest.mark.parametrize("legacy_read", [False, True])
def test_read_history_reclaims_only_a_duplicate_with_a_retained_receipt(legacy_read):
    original = _rank_one("plain", clause=" Use integer arithmetic.", legacy_read=legacy_read)
    projected = project_duplicate_envelope(original)
    assert projected is not None
    assert verify_certificate(projected.wire, projected.certificate)
    _, _, before = _semantic(original.wire)
    _, _, after = _semantic(projected.wire)
    assert before["objective"] == after["objective"]
    before_ledger = before["framefit5"]["action_ledger"]
    after_ledger = after["framefit5"]["action_ledger"]
    assert after_ledger["reads"] == before_ledger["reads"][1:]
    assert ledger_ids(after_ledger) == ledger_ids(before_ledger) == {"primary", "unique-call"}
    assert project_duplicate_envelope(projected) is None


def test_opaque_stateframe_lookalike_has_no_projection_authority():
    assert project_duplicate_envelope(_rank_one("plain", owned=False)) is None


def test_task_prefix_match_requires_ticket_authority():
    original = _rank_one("plain", wrapped=True, bind_ticket=False, history=False)
    assert project_duplicate_envelope(original) is None


def test_live_projection_copies_the_wrapped_task_verbatim():
    original = _rank_one("plain", wrapped=True, live_objective=True, history=False)
    before, old_messages, before_state = _semantic(original.wire)
    objective = before_state["objective"]
    assert objective["public_requirements"] == old_messages[1]["content"]
    assert old_messages[1]["content"].startswith("Task: ")

    projected = project_duplicate_envelope(original)
    assert projected is not None
    assert len(projected.wire) <= original.certificate.snapshot.byte_cap < len(original.wire)
    assert verify_certificate(projected.wire, projected.certificate)
    assert projected.certificate.witnesses == original.certificate.witnesses
    after, new_messages, after_state = _semantic(projected.wire)
    assert after["tools"] == before["tools"]
    assert new_messages[:2] == old_messages[:2]
    assert new_messages[3:] == old_messages[3:]
    assert after_state == {
        **before_state, "objective": {key: value for key, value in objective.items()
                                      if key != "public_requirements"},
    }
    different = _rank_one("plain", wrapped=True, live_objective=True, history=False,
                          clause=" Use integer arithmetic.")
    assert project_duplicate_envelope(different) is None


def test_repeated_read_metadata_is_reclaimed_with_all_nine_call_ids():
    call_ids = tuple(f"native_read_{i}" for i in range(1, 10))
    original = _rank_one("plain", clause=" Use integer arithmetic.", read_call_ids=call_ids,
                         overage=733)
    before, old_messages, before_state = _semantic(original.wire)
    before_frame = before_state["framefit5"]
    before_ledger = before_frame["action_ledger"]
    assert [row["call_ids"] for row in before_ledger["reads"]] == [[key] for key in call_ids]

    projected = project_duplicate_envelope(original)
    assert projected is not None
    assert len(projected.wire) <= original.certificate.snapshot.byte_cap < len(original.wire)
    assert verify_certificate(projected.wire, projected.certificate)
    assert projected.certificate.witnesses == original.certificate.witnesses
    assert projected.certificate.assignment == original.certificate.assignment
    after, new_messages, after_state = _semantic(projected.wire)
    assert after["tools"] == before["tools"]
    assert new_messages[:2] == old_messages[:2]
    assert new_messages[3:] == old_messages[3:]
    after_ledger = after_state["framefit5"]["action_ledger"]
    assert after_ledger == {
        **before_ledger, "reads": [{**before_ledger["reads"][-1], "call_ids": list(call_ids)}],
    }
    assert after_state == {**before_state, "framefit5": {**before_frame, "action_ledger": after_ledger}}
    assert ledger_ids(after_ledger) == ledger_ids(before_ledger) == set(call_ids)
    assert project_duplicate_envelope(projected) is None


def test_duplicate_requirement_recovery_passes_unit_scoped_ledger_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("STATEFRAME_BYTE_WALL_DEGRADE", "off")
    unit = _planted_unit()
    monkeypatch.setenv("STATEFRAME_WORKING_SET_ALLOCATOR", "on")
    monkeypatch.setattr(kernel_unit_policy, "active", lambda: SimpleNamespace(spec=unit))
    monkeypatch.setattr(framefit, "_next_sites", lambda _runtime, _context: [])
    monkeypatch.setattr("kernel_frame_source_snapshot.frame_source_snapshot",
                        lambda _runtime, _plan: None)
    initial = _rank_one("final_cache", path="pkg/reader.py",
                        read_call_ids=("native_read_1", "native_read_2", "native_read_3"))
    snap = initial.certificate.snapshot
    fixed = json.loads(snap.fixed_body)
    frame_message = fixed["messages"][2]
    payload = json.loads(frame_message["content"].removeprefix(_STATE_PREFIX))
    host_frame = payload["state"]["framefit5"]
    scoped = framefit.scope_typed_state_for_unit(host_frame, unit, root=tmp_path)
    payload["state"]["framefit5"] = scoped
    frame_message["content"] = _STATE_PREFIX + json.dumps(payload)
    snap = replace(snap, fixed_body=json.dumps(fixed).encode())
    assignment = {"target": FULL, "sibling": DEFERRED}
    original = render_assignment(snap, assignment, "final_cache")
    cap = len(original.wire) - 1_674
    original = render_assignment(replace(snap, byte_cap=cap), assignment, "final_cache")
    release = prepare.prepare_candidate(original.certificate.snapshot)
    assert isinstance(release, prepare.Blocked)
    assert release.reason is ReasonCode.BYTE_POLICY_DOMAIN_EXHAUSTED

    authorization = {"scope": "workspace", "generation": "1"}
    product_revision = "sha256:revision"
    runtime = SimpleNamespace(
        binding=lambda: {"product_revision": product_revision},
        _request_source_closure={"workspace_authorization": authorization},
        _framefit_action_context={"framefit5": host_frame},
        frame_ceiling=100_000,
        owner=SimpleNamespace(root=tmp_path),
    )
    before, before_messages, _ = _semantic(original.wire)
    allocation = SimpleNamespace(
        validate=lambda: None,
        identity={"product_revision": product_revision, "workspace_authorization": authorization,
                  "ledger_digest": identity(scoped["action_ledger"])},
        source_layout={"source_plan": {}},
        capacity={"frame_ceiling": runtime.frame_ceiling,
                  "token_ceiling": ENDPOINT_PROMPT_TOKEN_BUDGET,
                  "host_byte_ceiling": HARD_MAX_REQUEST_BYTES,
                  "template_environment": template_environment(),
                  "tool_schema_digest": identity(before["tools"]),
                  "system_messages_digest": identity([before_messages[0]])},
        site_inventory={"inventory_identity": [], "selected_identities": [], "open_sites": [],
                        "next_site": None, "encoding_mode": "full_inventory", "sites": []},
        optional_heads={"panel": None, "dependency_revisions": {}},
    )
    validate_allocation_authority(allocation, runtime, before_messages, before["tools"],
                                  check_layout=False)

    projected = project_duplicate_envelope(original)
    assert projected is not None
    assert len(projected.wire) <= cap < len(original.wire)
    after, messages, state = _semantic(projected.wire)
    validate_allocation_authority(allocation, runtime, messages, after["tools"], check_layout=False)
    assert verify_certificate(projected.wire, projected.certificate)
    assert messages[:2] == before_messages[:2]
    assert messages[3:] == before_messages[3:]
    assert state["objective"] == {"constraint": _UNIQUE}
    assert state["framefit5"]["action_ledger"] == scoped["action_ledger"]
    assert projected.certificate.witnesses == original.certificate.witnesses
