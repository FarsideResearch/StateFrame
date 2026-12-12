"""Exercise wall and count-limit terminals through the ordinary scripted CLI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest
import test_green_partial_done_continues_on_same_candidate as scripted
from _journal import measurement_journal_paths
from kernel_measurement import resolve_journal_blob_refs

from stateframe.replay_tape import Replayer

pytestmark = [
    pytest.mark.host_sandbox,
    pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets"),
]


def _advance_at_admission(monkeypatch, stage, *, expire_once=False, used_decisions=1):
    """Advance only the sandbox clock immediately before the target admission."""
    original = scripted._offline_launcher

    def launch(tmp_path, **kwargs):
        launcher = original(tmp_path, **kwargs)
        with (tmp_path / "sitecustomize.py").open("a") as shim:
            shim.write(
                '''
def advance_at_admission(module):
    if STAGE == "pre_send":
        from pathlib import Path

        charge_response = module.ContinuationLimits.charge_response
        marker = Path(EXPIRY_MARKER) if EXPIRY_MARKER else None

        def response_clock(budget, *, step=None):
            if budget.model_decisions_used == USED_DECISIONS and (marker is None or not marker.exists()):
                if marker is not None:
                    marker.write_text(str(budget._sandbox_seconds_remaining()))
                module.resume_sandbox_deadline(0)
            return charge_response(budget, step=step)

        module.ContinuationLimits.charge_response = response_clock
        return

    register = module.ContinuationLimits.register_tool_call

    def tool_clock(budget, *, step=None, tool=None):
        first_read = tool == "read" and budget.tool_calls_used == 0
        if first_read and STAGE == "dispatch":
            module.resume_sandbox_deadline(0)
        charged = register(budget, step=step, tool=tool)
        if first_read and charged and STAGE == "next_turn":
            module.resume_sandbox_deadline(0)
        return charged

    module.ContinuationLimits.register_tool_call = tool_clock

EnginePatches.patches["kernel_read_fixes"] = advance_at_admission
'''.replace("STAGE", repr(stage)).replace(
                    "EXPIRY_MARKER", repr(str(tmp_path / "clock-advanced") if expire_once else None)
                ).replace("USED_DECISIONS", str(used_decisions))
            )
        return launcher

    monkeypatch.setattr(scripted, "_offline_launcher", launch)


@pytest.mark.parametrize("stage", ("next_turn", "dispatch", "pre_send"))
def test_wall_expiry_has_its_own_cli_terminal(tmp_path, monkeypatch, stage):
    _advance_at_admission(monkeypatch, stage)
    read = scripted.step("read", path="pkg/a.py")
    steps = [read] if stage == "pre_send" else [
        {**read, "also": [scripted.step("read", path="pkg/b.py")]},
    ]

    result, run, provider = scripted._run(tmp_path, steps, max_turns=4)
    provider.assert_consumed()
    assert scripted._engine_result(run)["result"] == "DEADLINE_EXCEEDED", result.stdout + result.stderr
    assert not scripted._seals(run)

    events = scripted._events(run)
    expired, = [row for row in events if row["kind"] == "continuation_deadline_exhausted"]
    assert expired["reason"] == "sandbox_deadline"
    assert expired["responses_used"] == 1 < expired["response_budget"]
    assert expired["tool_calls_used"] == int(stage != "dispatch") < expired["tool_call_cap"]
    assert not any(row["kind"] in {"model_decision_cap_hit", "tool_attempt_cap_hit"} for row in events)
    assert any(row["kind"] == "stop_reason_classified" and row["stop_reason"] == "DEADLINE_EXCEEDED"
               for row in events)
    ended, = [row for row in events if row["kind"] == "attempt_terminated"]
    assert ended["stop_cause"] == "DEADLINE_EXCEEDED"
    journal, = measurement_journal_paths(run)
    disposition = resolve_journal_blob_refs(ended["result"], journal)["terminal_disposition"]
    assert disposition["stop_reason"] == "DEADLINE_EXCEEDED"
    assert disposition["accepted"] is False
    if stage == "pre_send":
        withheld, = [row for row in events if row["kind"] == "provider_request_not_dispatched"]
        assert withheld["reason_code"] == "response_budget_unavailable"
        assert not any(row["kind"] == "request_submitted" and row.get("request_id") == withheld["request_id"]
                       for row in events)
    else:
        assert any(row["kind"] == "native_batch_discarded" and row["reason"] == "deadline_exceeded"
                   for row in events)

    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["runtime_outcome"] == "budget_stop"
    assert summary["engine_terminal"]["result"] == "DEADLINE_EXCEEDED"
    assert result.returncode == 1
    assert "--run-timeout-seconds <seconds>" in result.stdout


@pytest.mark.parametrize("restore_checkpoint", (False, True), ids=("full-replay", "checkpoint"))
def test_resume_with_more_wall_time_replays_without_replenishing_count_limits(
    tmp_path, monkeypatch, restore_checkpoint,
):
    used_decisions = 2 if restore_checkpoint else 1
    _advance_at_admission(monkeypatch, "pre_send", expire_once=True, used_decisions=used_decisions)
    original_monitor = scripted.run_monitored

    def monitor(command, *, env, run_dir, **kwargs):
        first = original_monitor(
            [*command, "--run-timeout-seconds", "180", "--keep-checkpoints"],
            env=env, run_dir=run_dir, **kwargs,
        )
        assert first.returncode == 1
        assert scripted._engine_result(run_dir)["result"] == "DEADLINE_EXCEEDED"
        assert "--run-timeout-seconds <seconds>" in first.stdout
        assert (run_dir / "workspace/pkg/a.py").read_text() == "RATE = 2\n"
        assert list((run_dir / "checkpoints").glob("*/checkpoint.json"))
        assert 0 < float((tmp_path / "clock-advanced").read_text()) < 180
        return original_monitor(
            [*command[:2], "resume", str(run_dir), "--run-timeout-seconds", "300",
             "--quiet", "--keep-checkpoints"],
            env=env, run_dir=run_dir, expected_seconds=120,
            step="resume after expiry with a larger wall allowance",
        )

    monkeypatch.setattr(scripted, "run_monitored", monitor)
    prior_steps = [scripted.step("read", path="pkg/b.py")] if restore_checkpoint else []
    result, run, provider = scripted._run(
        tmp_path, [*prior_steps, scripted.EDIT_A, scripted.step("read", path="pkg/a.py"), scripted.DONE],
        task="Set RATE to 2 in pkg/a.py.", max_turns=4,
    )
    provider.assert_consumed()
    assert result.returncode == 0, result.stdout + result.stderr
    assert (run / "workspace/pkg/a.py").read_text() == "RATE = 2\n"
    assert (tmp_path / "repo/pkg/a.py").read_text() == "RATE = 1\n"
    previous_wire = run / "attempts/1/wire"
    for send in range(1, used_decisions + 1):
        name = f"{send:04d}.request.json"
        assert (run / "wire" / name).read_bytes() == (previous_wire / name).read_bytes()
    resumed_spec = json.loads((run / "spec.json").read_bytes())["resume"]
    if restore_checkpoint:
        assert resumed_spec["checkpoint"]["sends"] == 1
        assert '"kind":"checkpoint_verified"' in (run / "engine.log").read_text()
    else:
        assert resumed_spec.get("checkpoint") is None
    first_live_send = f"{used_decisions + 1:04d}"
    first_live = (run / "wire" / f"{first_live_send}.request.json").read_bytes()
    assert b"sandbox_seconds_remaining=limited (wall allowance 300s)" in first_live
    count_limits = f"model_decisions_remaining={4 - used_decisions}; tool_attempts_remaining={16 - used_decisions};"
    assert count_limits.encode() in first_live
    original_time = json.loads((previous_wire / f"{used_decisions:04d}.time-left.json").read_bytes())
    resumed_time = json.loads((run / "wire" / f"{first_live_send}.time-left.json").read_bytes())
    assert original_time["time_allowance_seconds"] == 180
    assert resumed_time["time_allowance_seconds"] == 300
    assert 0 < original_time["seconds_left"] < resumed_time["seconds_left"] < 300
    sends = [json.loads(row) for row in (run / "sends.jsonl").read_text().splitlines()]
    checkpoint_prefix = [False] if restore_checkpoint else []
    assert [bool(row.get("replayed")) for row in sends] == [*checkpoint_prefix, True, False, False]


def test_replay_wall_declaration_keeps_other_fields_under_strict_comparison(tmp_path):
    line = (
        "[CONTINUATION LIMITS | stateframe-continuation-limits/1] "
        "model_decisions_remaining=4; tool_attempts_remaining=16; automatic_checks_remaining=4; "
        "terminal_reserves_remaining=2; funded_terminal_responses_remaining=0; "
        "output_reservation_tokens=48000; sandbox_seconds_remaining=limited (wall allowance 180s); "
        "next_action_admission=allowed; cap_stop_reasons=model_decisions|tool_attempts|automatic_checks|"
        "terminal_reserve|output_reservation|sandbox_deadline"
    )

    def wire(*messages):
        return json.dumps({"messages": [{"role": role, "content": text} for role, text in messages]}).encode()

    request = tmp_path / "0001.request.json"
    response = tmp_path / "0001.response.json"
    response.write_bytes(b"{}")
    item = {"send": 1, "request": str(request), "response": str(response),
            "response_sha256": hashlib.sha256(response.read_bytes()).hexdigest()}
    request.write_bytes(wire(("tool", line)))
    assert Replayer([item], strict=True).wall_label_for_rebuild() is None
    quoted = line.replace("180s", "500s")
    request.write_bytes(wire(("system", line), ("user", f"Quoted log:\n{quoted}")))
    assert Replayer([item], strict=True).wall_label_for_rebuild() is None

    sidecar = tmp_path / "0001.time-left.json"
    sidecar.write_text('{"seconds_left": 120, "time_allowance_seconds": 180}')
    assert Replayer([item], strict=True).wall_label_for_rebuild() == "limited (wall allowance 180s)"

    request.write_bytes(wire(("user", line)))
    sidecar.write_text('{"seconds_left": 200, "time_allowance_seconds": 300}')
    same = Replayer([item], strict=True)
    assert same.wall_label_for_rebuild() == "limited (wall allowance 180s)"
    assert same.answer(request.read_bytes()) == b"{}"
    assert same.wall_label_for_rebuild() is None

    changed = Replayer([item], strict=True)
    assert changed.wall_label_for_rebuild() == "limited (wall allowance 180s)"
    assert changed.answer(wire(("user", line.replace("decisions_remaining=4", "decisions_remaining=5")))) is None
    assert changed.diverged is not None


@pytest.mark.parametrize(("stop", "count_kind"), (
    ("TOOL_CALL_CAP", "tool_attempt_cap_hit"),
    ("RESPONSE_BUDGET_EXHAUSTED", "model_decision_cap_hit"),
))
def test_genuine_count_limits_keep_their_cli_terminals(tmp_path, stop, count_kind):
    read = scripted.step("read", path="pkg/a.py")
    turns, steps = 1, [read]
    if stop == "TOOL_CALL_CAP":
        turns = 2
        steps = [{**read, "also": [scripted.step("read", path=path) for path in (
            "pkg/b.py", "pkg/reference.py", "pkg/__init__.py", "tests/test_visible.py",
            "pkg/a.py", "pkg/b.py", "pkg/reference.py",
        )]}]
    result, run, provider = scripted._run(tmp_path, steps, max_turns=turns)
    provider.assert_consumed()
    assert scripted._engine_result(run)["result"] == stop, result.stdout + result.stderr
    assert not scripted._seals(run)
    events = scripted._events(run)
    assert not any(row["kind"] == "continuation_deadline_exhausted" for row in events)
    cap, = [row for row in events if row["kind"] == count_kind]
    if stop == "TOOL_CALL_CAP":
        assert cap["tool_calls_used"] == cap["tool_call_cap"] == 4 * turns
    else:
        assert cap["responses_used"] == cap["response_budget"] == turns
    assert any(row["kind"] == "stop_reason_classified" and row["stop_reason"] == stop for row in events)


def test_deadline_after_a_valid_notice_seals_the_partial_candidate(tmp_path):
    # Exercise the public coverage and submission owner in isolation from
    # separately governed spec witnesses and their independent provider calls.
    rel_profile = "stateframe/profiles/r2hc3.json"
    original = json.loads((scripted.ROOT / "src" / rel_profile).read_bytes())
    original["switches"].update(STATEFRAME_SPEC_WITNESSES="off")
    profile_root = tmp_path / "profiles"
    profile = profile_root / rel_profile
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps(original))

    result, run, provider = scripted._run(
        tmp_path, [scripted.EDIT_A, scripted.DONE],
        profile_source=profile_root, deadline_at_done=60, max_turns=4,
    )
    provider.assert_consumed()
    assert len(provider.requests) == 2, result.stdout + result.stderr
    assert scripted._engine_result(run)["result"] == "PARTIAL", result.stdout + result.stderr
    events = scripted._events(run)
    scripted._assert_notice_before_limit_submission(events, "pkg/b.py", "sandbox_deadline")
    seal, = scripted._seals(run)
    original = tmp_path / "repo"
    expected = {path.relative_to(original).as_posix(): path.read_text() for path in original.rglob("*.py")}
    expected["pkg/a.py"] = "RATE = 2\n"
    assert json.loads(seal.read_bytes())["writes"] == expected


def test_scripted_launcher_keeps_popen_hookable(tmp_path):
    """The engine's orphan reaper wraps Popen._execute_child; the launcher shim must leave that reachable."""
    scripted._offline_launcher(tmp_path)
    probe = ("import subprocess; assert isinstance(subprocess.Popen, type); "
             "assert callable(subprocess.Popen._execute_child); print('ok')")
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": str(tmp_path), "SF_TEST_UNIX_PROVIDER": "unused"})
    assert result.stdout.strip() == "ok", result.stdout + result.stderr
