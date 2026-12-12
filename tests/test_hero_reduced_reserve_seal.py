"""The reduced HERO prompt ceiling remains authoritative through sealing and dispatch."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest

from test_hero_reduced_output_reserve import _hero_size, _measure_tokens
import test_hero_fail_open as hero_fail_open


hero_replay = hero_fail_open.replay

FIXTURE = (Path(__file__).parent / "fixtures" / "hero_fail_open"
           / "fx-pk2-8162-perms-sd" / "requests" / "0005.json")


def _recorded_request():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _required_permissions_files(runtime):
    sources = {
        "vaultdocs/errors.py": "class VaultdocsError(Exception):\n    pass\n",
        "vaultdocs/permissions.py": (
            "from dataclasses import dataclass\n\n"
            "@dataclass(frozen=True)\n"
            "class WorkspacePermission:\n"
            "    workspace: str\n"
            "    access: str\n"
        ),
        "tests/visible/test_permissions_shape.py": (
            "from vaultdocs.permissions import WorkspacePermission\n\n"
            "def test_permissions_shape():\n"
            "    assert WorkspacePermission('docs', 'read').access == 'read'\n"
        ),
    }
    for relative, content in sources.items():
        target = runtime.owner.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    runtime.owner.task_row = {
        "files": ["vaultdocs/errors.py", "vaultdocs/permissions.py"],
        "msg": "Add workspace permissions to Vaultdocs.",
    }
    runtime.owner.f2p_ids = ["tests/visible/test_permissions_shape.py"]


def _qualify_recorded_request(monkeypatch, runtime, capture, body, *, prompt_tokens,
                             frame_ceiling=65_536):
    """Run the production candidate builder through allocation, final proof, and seal."""
    import kernel_request_candidate as candidates
    import kernel_request_budget as budget
    import kernel_wire_truth_gate as truth
    from kernel_final_wire_allocation import build_qualified_request
    from kernel_provider_dialect import ProviderCapabilities
    from kernel_request_diet import RequestTokenMeter
    from kernel_working_set_prepare import Measurement

    capture.request_action_contract = {
        "admitted_tool_schemas": copy.deepcopy(body.get("tools", [])),
    }
    capture._request_source_closure_override = runtime._request_source_closure
    capture._framefit5_task_message = copy.deepcopy(body["messages"][1])
    capture._framefit5_semantic_messages = copy.deepcopy(body["messages"])
    capture._framefit5_newest_user_suffix = ()
    capture._ensure_final_wire_ticket = lambda value: value
    capture._assert_wire_string_hygiene = lambda _wire: None
    capture._request_capture_pre_wire_extensions = lambda *args, **kwargs: {}
    runtime.binding = lambda: {}
    runtime.prepared_binding = runtime.binding()
    runtime._active_capture = capture
    runtime.frame_ceiling = frame_ceiling
    runtime.current_request_id = capture.request_id
    runtime.owner.current_request_id = capture.request_id
    monkeypatch.setenv("STATEFRAME_WORKING_SET_STABLE_FIRST", "off")
    monkeypatch.setenv("STATEFRAME_FINAL_CACHE_LAYOUT", "off")
    runtime.journal.manifest = {}
    meter = RequestTokenMeter(disabled=True)
    meter.endpoint = "http://127.0.0.1:1/tokenize"
    meter.bind_request(capture.request_id, capture.request_id)
    runtime._request_token_meter = meter
    capture._request_token_meter = meter
    monkeypatch.setattr(budget, "_request_token_meter", lambda *args, **kwargs: meter)

    def measure(wire):
        value = json.loads(wire)
        measured = (1_000 if all(row.get("role") in {"system", "developer"}
                                 for row in value.get("messages", ())) else prompt_tokens)
        return Measurement(measured, measured, "tokenize", meter.tokenizer_identity(value))

    monkeypatch.setattr("kernel_working_set_live.live_measure", lambda _meter: measure)

    # Since 817bafbc a context setting must match the live server slot. The endpoint below is
    # fictional, so report a slot equal to the configured window.
    import kernel_endpoint_size
    monkeypatch.setattr("kernel_context_capacity.probe_n_ctx",
                        lambda *_args, **_kwargs: kernel_endpoint_size.ENDPOINT_SIZE.context_tokens)

    monkeypatch.setattr("kernel_request_kind.classify", lambda *args: True)
    monkeypatch.setattr(truth, "capture_context", lambda *args, **kwargs: {})
    monkeypatch.setattr("kernel_wire_truth_facts.require_fact_context", lambda value: value)
    monkeypatch.setattr(truth, "enabled", lambda: False)
    monkeypatch.setattr("kernel_read_once.append_final_message", lambda _runtime, rows: rows)
    monkeypatch.setattr(candidates, "render_candidate", lambda _capture, _runtime, value: value)
    monkeypatch.setattr("kernel_provider_dialect.capabilities_for",
                        lambda *args, **kwargs: ProviderCapabilities(dialect="llama.cpp"))

    def author_tool_surface(candidate, _runtime, value, *, request_id, **_kwargs):
        from kernel_wire_truth_gate import schema_digest

        tools = copy.deepcopy(value.get("tools", []))
        names = [tool.get("function", {}).get("name", "") for tool in tools]
        candidate.final_tool_surface = {
            "schema": "stateframe-final-tool-surface/1", "request_id": request_id,
            "tools": tools, "names": names, "tool_schema_digest": schema_digest(tools),
        }

    monkeypatch.setattr("kernel_request_tool_surface.author_final_tool_surface",
                        author_tool_surface)
    monkeypatch.setattr("kernel_cache_layout_candidate.compose_stable_guidance",
                        lambda _capture, value: value)
    monkeypatch.setattr("kernel_greenfact.maybe_append_greenfact",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr("kernel_stateframe_framefit5.validate_final_product_boundary",
                        lambda *args, **kwargs: {})
    monkeypatch.setattr("kernel_request_source_window.verify_final_source_delivery",
                        lambda *args, **kwargs: {
                            "status": "COMPLETE", "proof_status": "VERIFIED",
                            "workspace_authorization": {
                                "scope": "hero", "generation": "hero",
                                "status": "VERIFIED",
                            }})
    monkeypatch.setattr("kernel_completion_owner.assert_request_action_contract",
                        lambda *args, **kwargs: None)

    return build_qualified_request(
        capture, runtime, body, endpoint="http://127.0.0.1:1/v1/chat/completions", key="",
    )


def test_recorded_permissions_request_seals_and_dispatches_with_reduced_reserve(
        hero_replay, monkeypatch, tmp_path):
    from kernel_measurement import _request_bytes_for_capture
    from stateframe.scripted_endpoint import Script, serve

    size = _hero_size(monkeypatch)
    _prepare, runtime, capture, events = hero_replay
    events.clear()
    _required_permissions_files(runtime)
    body = _recorded_request()

    record = _qualify_recorded_request(
        monkeypatch, runtime, capture, body, prompt_tokens=33_603)
    assert record.measurement.max_prompt_tokens == (
        size.context_tokens - size.minimum_output_tokens - size.safety_tokens)
    reduced, = [fields for kind, fields in events if kind == "output_reserve_reduced"]
    assert reduced["request_id"] == capture.request_id
    assert reduced["prompt_tokens"] == 33_603
    fitted_output = size.context_tokens - 33_603 - size.safety_tokens
    assert reduced["output_tokens"] == fitted_output
    assert reduced["prompt_limit"] == record.measurement.max_prompt_tokens
    assert capture.request_budget_final_wire["output_reserve_reduced"] == (
        capture._hero_output_reserve_reduced)

    script = Script({"model": body["model"], "steps": []})
    server = serve(script)
    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    try:
        _request_bytes_for_capture(
            capture, record.wire, endpoint, "", deadline=time.monotonic() + 20,
            socket_timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert len(script.requests) == 1
    assert script.requests[0]["max_tokens"] == fitted_output
    assert json.loads(record.wire)["max_tokens"] == fitted_output


def test_late_action_coverage_refit_keeps_reduced_output_authority(hero_replay, monkeypatch):
    import kernel_working_set_live as live
    from test_framefit_action_coverage_degrade import _replay

    size = _hero_size(monkeypatch)
    _, runtime, capture, events = hero_replay
    _required_permissions_files(runtime)
    _, action_context, journal, _ = _replay()
    reconcile = live._reconcile_coverage_before_certification
    seen_initial = False

    def reconcile_after_allocation(body, owner, candidate):
        nonlocal seen_initial
        # The producer's action frontier becomes visible after the first allocation.
        if seen_initial:
            # Supply the updated coverage index to its consumer. The independent
            # edit-site inventory belongs to the recorded permissions request.
            owner = copy.copy(owner)
            owner._framefit_action_context = action_context
        seen_initial = True
        return reconcile(body, owner, candidate)

    monkeypatch.setattr(live, "_reconcile_coverage_before_certification", reconcile_after_allocation)
    events.clear()
    record = _qualify_recorded_request(
        monkeypatch, runtime, capture, _recorded_request(), prompt_tokens=33_649,
        frame_ceiling=40_000)

    assert any(kind == "working_set_recertified" and fields["request_id"] == capture.request_id
               for kind, fields in events)
    assert any(row["kind"] == "framefit_action_coverage_degraded" for row in journal.records)
    receipt = capture.request_budget_final_wire
    assert receipt["max_prompt_tokens"] == record.measurement.max_prompt_tokens == 40_000
    assert receipt["output_reserve_reduced"]["expected_prompt_limit"] == size.prompt_budget
    assert record.measurement.prompt_tokens == 33_649
    assert json.loads(record.wire)["max_tokens"] == size.context_tokens - 33_649 - size.safety_tokens


def test_impossible_hero_request_keeps_the_typed_stop(hero_replay, monkeypatch):
    from kernel_working_set_live import prepare_live
    from kernel_working_set_stop import WorkingSetSuspended

    size = _hero_size(monkeypatch)
    _prepare, runtime, capture, events = hero_replay
    _required_permissions_files(runtime)
    events.clear()
    _measure_tokens(monkeypatch, 50_000)

    with pytest.raises(WorkingSetSuspended) as stopped:
        prepare_live(capture, runtime, _recorded_request(),
                     dialect="llama.cpp", reasoning_mode="on")

    outcome = stopped.value.outcome()
    proof = outcome["suspension"]["proof"]
    assert outcome["reason_code"] == "HERO_REQUIRED_SOURCE_OVER_CAP"
    assert proof["verified"] is True
    assert proof["measured_tokens"] == 50_000
    assert proof["token_cap"] == (
        size.context_tokens - size.minimum_output_tokens - size.safety_tokens)


def test_normal_budget_seal_is_legacy_byte_identical_without_reduction(
        hero_replay, monkeypatch, tmp_path):
    _prepare, runtime, capture, events = hero_replay
    events.clear()
    runtime.owner.task_row = {"files": [], "msg": ""}
    runtime.owner.f2p_ids = []
    body = _recorded_request()
    _measure_tokens(monkeypatch, 1_000)

    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    _, legacy_runtime, legacy_capture, legacy_events = hero_fail_open.replay.__wrapped__(
        legacy_root, monkeypatch)
    legacy_runtime.owner.task_row = {"files": [], "msg": ""}
    legacy_runtime.owner.f2p_ids = []
    with monkeypatch.context() as legacy:
        legacy.setattr(
            "kernel_working_set_live.hero_send_prompt_limit",
            lambda _capture, ordinary, fitted=None, **_kwargs: (
                min(ordinary, fitted) if type(fitted) is int else ordinary),
        )
        before = _qualify_recorded_request(
            legacy, legacy_runtime, legacy_capture,
            copy.deepcopy(body), prompt_tokens=1_000)

    record = _qualify_recorded_request(
        monkeypatch, runtime, capture, body, prompt_tokens=1_000)

    assert not [row for row in events if row[0] == "output_reserve_reduced"]
    assert not [row for row in legacy_events if row[0] == "output_reserve_reduced"]
    assert record.wire == before.wire
    assert record.measurement.max_prompt_tokens == before.measurement.max_prompt_tokens
    assert record.measurement.max_prompt_tokens <= 28_512
