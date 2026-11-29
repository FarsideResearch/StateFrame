"""Keep HERO's sealed evidence pin through whole-source request fitting."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from _hero_workspace import copy_workspace


FIXTURES = Path(__file__).with_name("fixtures") / "hero_fail_open"
CASES = (
    "fx-sd1-8162-quota-sd-liveness90",
    "fx-sd1-8163-migrate-sd-liveness90",
)


def test_hero_workspace_fixtures_are_not_selected_as_changed_pytest_modules():
    selected = sorted(path.relative_to(FIXTURES).as_posix()
                      for path in FIXTURES.rglob("test_*.py"))
    assert selected == []


def _shipped_switches(monkeypatch):
    profile = json.loads((Path(__file__).parents[1] / "src/stateframe/profiles/r2hc3.json").read_text())
    for name, value in profile["switches"].items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("LLAMA_CPP_TOKENIZE_URL", raising=False)


def _replay(case, tmp_path, monkeypatch, *, capacity=None):
    _shipped_switches(monkeypatch)
    record = json.loads((FIXTURES / case / "request.json").read_text())
    workspace = tmp_path / "workspace"
    copy_workspace(FIXTURES / case / "workspace", workspace)

    from kernel_completion_owner import (
        _contract_decision_digest,
        _digest,
        _wire_evidence_pin,
        record_owner_block,
    )
    import kernel_endpoint_size as endpoint_size
    import kernel_request_budget as request_budget
    from kernel_request_candidate import render_candidate
    from kernel_request_diet import RequestTokenMeter
    from kernel_request_seal import OwnerPresentation
    from kernel_working_set_live import prepare_live
    from test_read_receipts import runtime as receipt_runtime

    # Pytest can import these modules before the profile is set. The CLI
    # starts a child with the resolved profile before importing either.
    size = endpoint_size.resolve_endpoint_size()
    monkeypatch.setattr(endpoint_size, "ENDPOINT_SIZE", size)
    monkeypatch.setattr(request_budget, "ENDPOINT_SIZE", size)

    runtime = receipt_runtime(tmp_path)
    runtime.owner = SimpleNamespace(root=workspace, task_row=record["task_row"], f2p_ids=[])
    runtime._check_output_receipts = {"fixture-check": record["check"]}
    plan = {
        "paths": [], "units": [], "source_contents": {}, "revisions": {},
        "workspace_authorization": {"scope": "hero", "generation": "hero"},
        "scope_source": "discovery", "read_only_empty_scope": True,
        "read_source_receipts": {},
    }
    runtime._request_source_closure = plan

    state_row = next(row for row in record["messages"]
                     if (row.get("content") or "").startswith("[StateFrame]\n"))
    frame = json.loads(state_row["content"].split("\n", 1)[1])["state"]["framefit5"]
    protocol = frame["owner_protocol"]
    blocks = record["contract"]["owner_blocks"]
    record_owner_block(runtime, "evidence_pin", protocol["evidence_pin"],
                       block_id=blocks["evidence_pin"]["id"], request_id=record["request_id"])
    record_owner_block(runtime, "menu", record["tools"],
                       block_id=blocks["menu"]["id"], request_id=record["request_id"])

    capture = SimpleNamespace(
        request_id=record["request_id"], step=record["request_step"], journal=runtime.journal,
        _request_source_closure_override=plan,
        request_action_contract=record["contract"],
        _framefit5_semantic_messages=copy.deepcopy(record["messages"]),
        _framefit5_task_message=record["messages"][1],
    )
    capture.owner_presentation = OwnerPresentation.capture(
        runtime, record["contract"], record["messages"])
    runtime._active_capture = capture

    # This deterministic tokenizer keeps the test offline while approximating
    # the recorded local tokenizer's prompt count under the shipped profile.
    runtime._request_token_meter = RequestTokenMeter(
        tokenizer=lambda text: (len(text) + 3) // 4, template_overhead_tokens=0)
    if capacity is not None:
        monkeypatch.setattr(request_budget, "_lean_request_limits",
                            lambda *_args, **_kwargs: (capacity, 28_512))

    body = {"model": "local", "messages": copy.deepcopy(record["messages"]),
            "tools": record["tools"], "max_tokens": 48_000}
    assembled = render_candidate(capture, runtime, body)
    _body, prepared = prepare_live(
        capture, runtime, assembled, dialect="llama.cpp", reasoning_mode="on")
    wire = json.loads(prepared.wire)

    # Re-seal just the serialized surface under test. Tool fitting can change
    # the menu independently; the evidence-pin wire digest remains the exact
    # digest from the recorded owner contract.
    tools = wire["tools"]
    names = [tool["function"]["name"] for tool in tools]
    menu_digest = _digest(tools)
    contract = {
        "advertised_actions": names,
        "admitted_tool_schemas": tools,
        "tool_schema_digest": menu_digest,
        "owner_blocks": {"menu": {"digest": menu_digest}},
        "evidence_pin_digest": record["contract"]["evidence_pin_digest"],
        "evidence_pin_wire_digest": record["contract"]["evidence_pin_wire_digest"],
    }
    contract["decision_digest"] = _contract_decision_digest(contract)
    from kernel_completion_owner import assert_request_action_contract

    assert_request_action_contract(
        None, wire["messages"], tools, request_id=record["request_id"],
        frozen_contract=contract)
    pin, count = _wire_evidence_pin(wire["messages"])
    assert count == 1
    assert _digest([pin]) == record["contract"]["evidence_pin_wire_digest"]
    return record, assembled, wire, prepared, capture, runtime


@pytest.mark.parametrize("case", CASES)
def test_recorded_sd1_rows_keep_the_contract_pin_under_shipped_profile(
        case, tmp_path, monkeypatch):
    _record, _assembled, _wire, _prepared, _capture, _runtime = _replay(
        case, tmp_path, monkeypatch)


@pytest.mark.parametrize("case,capacity", [
    ("fx-sd1-8162-quota-sd-liveness90", 105_000),
    ("fx-sd1-8163-migrate-sd-liveness90", 100_000),
])
def test_whole_source_scaffolding_cuts_keep_the_required_pin(
        case, capacity, tmp_path, monkeypatch):
    record, assembled, wire, prepared, capture, _runtime = _replay(
        case, tmp_path, monkeypatch, capacity=capacity)
    assert prepared.total_bytes <= prepared.cap
    certificate = capture._working_set_certificate
    task_paths = set(record["task_row"]["files"])
    task_sources = {slot.key for slot in certificate.snapshot.sources
                    if slot.kind == "task_source" and slot.identity.path in task_paths}
    assert task_sources
    assert any(witness.slot_id in task_sources and witness.mode == "FULL"
               for witness in certificate.witnesses)
    assert any((row.get("content") or "").startswith("[Public check output]")
               for row in wire["messages"])
    original_state = next(row["content"] for row in assembled["messages"]
                          if (row.get("content") or "").startswith("[StateFrame]\n"))
    fitted_state = next(row["content"] for row in wire["messages"]
                        if (row.get("content") or "").startswith("[StateFrame]\n"))
    original_frame = json.loads(original_state.split("\n", 1)[1])["state"]["framefit5"]
    fitted_frame = json.loads(fitted_state.split("\n", 1)[1])["state"]["framefit5"]
    assert len(fitted_state) < len(original_state)
    assert fitted_frame["owner_protocol"] == original_frame["owner_protocol"]
