"""A changing user suffix is replanned inside one fresh boundary recovery."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from _journal import measurement_events
import test_boundary_unrecoverable_live as live_case


_SCRIPT_STEPS = (
    {"tool": "read", "arguments": {"path": "vaultdocs/errors.py"}},
    {"tool": "file_create", "arguments": {
        "path": "vaultdocs/permissions.py",
        "content": '"""Policy-based permissions for Vaultdocs."""\n',
    }},
    {"tool": "done", "arguments": {}},
)


def _inject_suffix_changes(monkeypatch, *, mode: str) -> None:
    original_run = live_case.subprocess.run

    def run_with_child_injection(command, *args, **kwargs):
        wrapper = Path(command[2])
        source = wrapper.read_text()
        marker = "sys.argv = [child, run]\n"
        injection = f'''\
from collections.abc import Mapping as _Mapping
import json as _json
import kernel_frame_allocation_capture as _allocation_capture
from kernel_cache_layout_view import semantic_messages as _semantic_messages
from kernel_stable_wire_ownership import request_frame_index as _request_frame_index
from kernel_stateframe_f4 import latest_complete_tool_exchange
_original_capture_candidate = _allocation_capture.capture_candidate
_suffix_mutation_count = 0
_suffix_mutation_mode = {mode!r}
def _mutate_recovery_suffix(*args, **kwargs):
    global _suffix_mutation_count
    capture = kwargs.get("capture")
    context = getattr(capture, "_boundary_recovery_refit", None)
    if not isinstance(context, _Mapping):
        runtime = getattr(capture, "completion_owner_runtime", None)
        context = getattr(runtime, "_boundary_live_recovery_frame_pending", None)
    if (isinstance(context, _Mapping)
            and (_suffix_mutation_mode == "always" or _suffix_mutation_count == 0)):
        body = kwargs.get("body")
        physical = body.get("messages") if isinstance(body, dict) else None
        if isinstance(physical, list) and physical:
            certified_bytes = _json.dumps(body).encode()
            semantic = _semantic_messages(physical)
            exchange = latest_complete_tool_exchange(semantic)
            if exchange is not None:
                exchange_start = next(
                    start for start in range(len(semantic) - len(exchange), -1, -1)
                    if all(semantic[start + offset] is message
                           for offset, message in enumerate(exchange))
                )
                frame_index = _request_frame_index(
                    list(semantic), exchange_start=exchange_start, newest_count=0)
                suffix = semantic[frame_index + 1:exchange_start]
                if suffix:
                    stale = tuple(dict(message) for message in suffix)
                    stale[-1]["content"] += (
                        f"\\nlate boundary suffix update {{_suffix_mutation_count + 1}}"
                    )
                else:
                    # Keep the provider body certified and stale only the
                    # recovery capture's suffix ownership snapshot.
                    stale = ({{"role": "user", "content": "late boundary suffix v0"}},)
                _suffix_mutation_count += 1
                capture._framefit5_newest_user_suffix = stale
                assert _json.dumps(body).encode() == certified_bytes
    return _original_capture_candidate(*args, **kwargs)
_allocation_capture.capture_candidate = _mutate_recovery_suffix
'''
        assert marker in source
        wrapper.write_text(source.replace(marker, injection + marker, 1))
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(live_case.subprocess, "run", run_with_child_injection)


def _run(monkeypatch, tmp_path, *, suffix_changes: str | None):
    if suffix_changes is not None:
        _inject_suffix_changes(monkeypatch, mode=suffix_changes)
    return live_case._run_case(
        tmp_path,
        initial_output_tokens=4000,
        # Request steps are zero-based. Fail the send following file_create.
        fault_steps=(2,),
        expected_output_tokens=45_000,
        prompt_budget=None,
        max_turns=5,
        assert_consumed=False,
        task_text=None,
        script_steps=_SCRIPT_STEPS,
    )


@pytest.mark.host_sandbox
def test_one_suffix_change_replans_and_dispatches_within_the_recovery_turn(
        monkeypatch, tmp_path):
    run, _requests, _task_result_path = _run(
        monkeypatch, tmp_path, suffix_changes="once")
    events = measurement_events(run)
    replans = [row for row in events if row.get("kind") == "boundary_recovery_replanned"]
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    refits = [row for row in events if row.get("kind") == "boundary_recovery_refit"]

    assert [(row.get("outcome"), row.get("reason")) for row in replans] == [
        ("replanned", "newest_user_suffix_changed_during_allocation"),
    ]
    assert recoveries[0]["outcome"] == "retry_scheduled"
    assert len(refits) == 1
    assert refits[0]["outcome"] == "fit"
    resumed_id = replans[0]["request_id"]
    submitted = [row for row in events if row.get("kind") == "request_submitted"
                 and row.get("request_id") == resumed_id]
    assert len(submitted) == 1
    assert any(row.get("kind") == "FIRED_ON_WIRE"
               and row.get("request_id") == resumed_id for row in events)


@pytest.mark.host_sandbox
def test_repeated_suffix_changes_end_with_a_typed_replan_reason(monkeypatch, tmp_path):
    run, _requests, _task_result_path = _run(
        monkeypatch, tmp_path, suffix_changes="always")
    events = measurement_events(run)
    replans = [row for row in events if row.get("kind") == "boundary_recovery_replanned"]
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    result = json.loads((run / "engine-result.json").read_text())["result"]

    assert [row.get("outcome") for row in replans] == [
        "replanned", "replanned", "exhausted",
    ]
    assert all(row.get("reason") == "newest_user_suffix_changed_during_allocation"
               for row in replans)
    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "failed"]
    failure = recoveries[-1]["failure"]
    assert failure["error_class"] == "BoundaryRecoverySuffixReplanExhausted"
    assert "newest user suffix" in failure["error_detail"]
    assert failure["boundary_stop_code"] == "boundary_recovery_suffix_unstable"
    assert result["result"] == "HARNESS_CONTRACT"


@pytest.mark.host_sandbox
def test_normal_fresh_boundary_recovery_has_no_suffix_replan_rows(monkeypatch, tmp_path):
    run, _requests, _task_result_path = _run(
        monkeypatch, tmp_path, suffix_changes=None)
    events = measurement_events(run)
    recoveries = [row for row in events if row.get("kind") == "boundary_live_recovery"]
    refits = [row for row in events if row.get("kind") == "boundary_recovery_refit"]

    assert not any(row.get("kind") == "boundary_recovery_replanned" for row in events)
    assert [row.get("outcome") for row in recoveries] == ["retry_scheduled", "continued"]
    assert len(refits) == 1
    assert refits[0]["outcome"] == "fit"
