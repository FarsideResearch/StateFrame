"""What a stopped run gives a continuation, and which stopped runs are refused. No engine is started."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from _journal import journal_events, write_journal_bytes
from _resume_fixture import SEED, lock_held_elsewhere, stopped_run, tree

from stateframe import cli, run_capsule, run_continuation, runner
from stateframe.endpoint import Endpoint
from stateframe.engine import kernel_run_capsule as codec
from stateframe.engine.kernel_tool_settings import ToolSettings
from stateframe.resume import ENGINE_LOCK, ResumeRefused

OTHER = {"shipped_hash": "0" * 64}


def capture(run: Path, index: int, files: dict[str, bytes], deleted: tuple[str, ...] = (), **extra) -> Path:
    folder = run / "worker" / "candidates"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{index:04d}.json"
    path.write_text(json.dumps({
        "capture": "stateframe-compact/1", "proposals": index, "deleted_files": list(deleted),
        "files_base64": {name: base64.b64encode(data).decode() for name, data in files.items()},
        "file_hashes": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}, **extra}))
    return path


def derive(run: Path, **options) -> run_capsule.Capsule:
    return run_capsule.derive(run, run_capsule.read_spec(run), **options)


def refused(run: Path, **options) -> str:
    before = tree(run)
    with pytest.raises(ResumeRefused) as caught:
        derive(run, **options)
    assert tree(run) == before
    return str(caught.value)


@pytest.fixture
def run(tmp_path) -> Path:
    return stopped_run(tmp_path, engine_source=OTHER)


def test_only_another_release_is_another_release(tmp_path):
    same = run_capsule.read_spec(stopped_run(tmp_path / "same"))
    assert not run_capsule.other_release(same)
    assert run_capsule.other_release({**same, "engine_source": OTHER})
    assert not run_capsule.other_release({**same, "engine_source": {}})


def test_the_newest_step_is_restored_and_nothing_is_written(run):
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    capture(run, 2, {"app.py": b"VALUE = 3\r\n", "logo.bin": b"\x00\xff"})
    before = tree(run)
    assert derive(run).files == {"app.py": b"VALUE = 3\r\n", "logo.bin": b"\x00\xff"}
    assert tree(run) == before


def test_a_file_equal_to_the_start_is_not_a_change(run):
    capture(run, 1, {"app.py": b"VALUE = 1\n"})
    assert derive(run).files == {}


def test_a_deletion_is_carried(run):
    (run / "parent/other.py").write_bytes(b"OTHER = 1\n")
    capture(run, 1, {}, deleted=("app.py",))
    result = derive(run)
    assert result.files == {"app.py": None}
    assert '"app.py": "deleted"' in result.session_context


def test_a_copy_of_an_older_passing_step_is_not_the_newest_work(run):
    from stateframe.engine.kernel_bridge_evidence import delivery_record

    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    capture(run, 2, {"app.py": b"VALUE = 3\n"})
    promoted = capture(run, 3, {"app.py": b"VALUE = 2\n"})
    delivery_record(promoted).write_text(json.dumps({
        "capture": promoted.name, "capture_sha256": hashlib.sha256(promoted.read_bytes()).hexdigest(),
        "receipt_id": "r", "retained_capture": "0001.json"}))
    assert derive(run).files == {"app.py": b"VALUE = 3\n"}


@pytest.mark.parametrize("damage", ["torn", "digest"])
def test_a_damaged_step_falls_back_and_says_so(run, damage):
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    newest = capture(run, 2, {"app.py": b"VALUE = 3\n"}, **(
        {"file_hashes": {"app.py": "0" * 64}} if damage == "digest" else {}))
    if damage == "torn":
        newest.write_bytes(newest.read_bytes()[:40])
    result = derive(run)
    assert result.files == {"app.py": b"VALUE = 2\n"} and result.unreadable == 1
    assert "last_step_was_interrupted" in result.session_context


def test_only_damaged_steps_are_refused(run):
    capture(run, 1, {"app.py": b"x"}).write_text("{")
    assert "[CAPTURE_DAMAGED]" in refused(run)


def test_a_stop_inside_a_step_is_reported_without_naming_worker_files(run):
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    live = run / "worker/continuation-workspaces/a/repo"
    live.mkdir(parents=True)
    (live / "app.py").write_bytes(b"VALUE = 2\n")
    (live / "hidden_witness.py").write_bytes(b"secret check")
    assert not derive(run).unfinished
    (live / "app.py").write_bytes(b"VALUE = 9\n")
    result = derive(run)
    assert result.unfinished and result.live_tree == live and result.files == {"app.py": b"VALUE = 2\n"}
    assert "hidden_witness" not in result.session_context


@pytest.mark.parametrize("name", ["../out.py", "/etc/passwd", "a//b.py", ".git/config", "a/../b.py", ""])
def test_an_unsafe_path_is_refused(run, name):
    capture(run, 1, {name: b"x"})
    assert "[UNSAFE_PATH]" in refused(run)


@pytest.mark.parametrize("change,code", [
    ({"hooks": {}}, "HOOKS"), ({"mutations": {}}, "MUTATIONS"), ({"parallel_mode": "auto"}, "SUBFRAMES"),
    ({"routes": {"roles": {}}}, "ROUTES"), ({"mcp_tools_digest": "x"}, "MCP"),
    ({"tool_settings": {"tools_files": [{}]}}, "CUSTOM_TOOLS"), ({"skills": [{}]}, "SKILLS"),
    ({"powerups": {"a": 1}}, "POWERUPS"), ({"execution_boundary": {}}, "CONTAINER"),
    ({"yolo": True}, "HOST_AUTHORIZATION"), ({"tool_settings": {"host_authorization": {}}}, "HOST_AUTHORIZATION"),
    ({"environment": {"STATEFRAME_EDIT_SCOPE_WIDEN": "on"}}, "SCOPE_WIDEN")])
def test_runs_with_state_a_capsule_cannot_carry_are_refused(tmp_path, change, code):
    assert f"[{code}]" in refused(stopped_run(tmp_path, engine_source=OTHER, **change))


@pytest.mark.parametrize("tool, reach, allowed", [
    ("shell", "local", True), ("git", "observation", True), ("shell", "external", None),
    ("parallel", "local", False), ("mutate", "observation", False)])
def test_a_call_that_was_cut_off_blocks_only_when_it_can_reach_outside_the_run(run, tool, reach, allowed):
    """A command killed inside the sandbox changed at most the run's own copy, and that copy is not taken over."""
    from stateframe.engine.kernel_tool_tape import ToolTape

    capture(run, 1, {"app.py": b"VALUE = 3\n"})
    ToolTape(run).intent(call_id="call_1", tool=tool, args={}, replay_class=reach,
                         capability_digest="0" * 64, definition_digest="0" * 64,
                         env_identity="0" * 64, pre_manifest_digest="0" * 64)
    if allowed is not True:
        message = refused(run)
        assert "may or may not have happened" in message
        assert ("shell (call_1)" in message and "--replay-external" in message and str(run) in message) is (allowed is None)
    if allowed is False:
        assert "may or may not have happened" in refused(run, replay_external=True)
        return
    capsule = derive(run, replay_external=allowed is None)
    assert capsule.unfinished and "last_step_was_interrupted" in capsule.session_context
    assert capsule.files == {"app.py": b"VALUE = 3\n"}
    facts = json.loads(capsule.session_context.partition("SESSION FACTS:\n")[2])
    assert "outside_operations_already_run" not in facts
    assert (facts.get("outside_operations_that_may_have_happened") or {}).get("calls") == (
        ["shell (call_1)"] if allowed is None else None)


def cut_off(run: Path, call: str, tool: str = "shell", reach: str = "local", *, definition: str | None = None, **args):
    from stateframe.engine.kernel_tool_tape import ToolTape

    ToolTape(run).intent(call_id=call, tool=tool, args=args, replay_class=reach, capability_digest="0" * 64,
                         definition_digest=definition, env_identity="0" * 64, pre_manifest_digest="0" * 64)


def outside_calls(context: str) -> tuple[list[str], list[str]]:
    facts = json.loads(context.partition("SESSION FACTS:\n")[2])
    return (facts.get("outside_operations_already_run", []),
            facts.get("outside_operations_that_may_have_happened", {}).get("calls", []))


def test_only_the_outside_call_of_several_cut_off_ones_is_named(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER, tool_settings=ToolSettings().as_dict())
    cut_off(run, "inside")
    cut_off(run, "outside", reach="external", command="curl -H 'Key: secret-1' x")
    message = refused(run)
    assert "shell (outside)" in message and "(inside)" not in message
    assert str(run / "tool-tape.jsonl") in message and "secret-1" not in message
    assert outside_calls(derive(run, replay_external=True).session_context) == ([], ["shell (outside)"])


@pytest.mark.parametrize("network, asks", [("full", True), ("loopback", False)])
def test_a_background_command_with_full_network_can_act_outside(tmp_path, network, asks):
    run = stopped_run(tmp_path, engine_source=OTHER, tool_settings=ToolSettings(shell_network=network).as_dict())
    cut_off(run, "job", reach="observation", command="serve", background=True)
    if asks:
        assert "shell (job)" in refused(run)
    assert outside_calls(derive(run, replay_external=asks).session_context) == ([], ["shell (job)"] if asks else [])


def test_outside_calls_are_known_through_every_continuation(tmp_path):
    """The run in between stopped before its first request, so nothing else would tell the next one."""
    calls = [{"call_id": "sent", "tool": "send_mail"}, {"call_id": "cut", "tool": "shell", "uncertain": True}]
    run = stopped_run(tmp_path, engine_source=OTHER, continued_from={
        "run": "earlier", "turns_used": 1, "max_turns": 9, "outside_calls": [*calls, "damaged", {"tool": 3}]})
    journal(run, {"kind": "run_capsule_restored"})
    capsule = derive(run)
    assert outside_calls(capsule.session_context) == (["send_mail (sent)"], ["shell (cut)"])
    assert capsule.outside_calls == calls


def test_a_running_engine_is_refused(run):
    with lock_held_elsewhere(run / ENGINE_LOCK):
        assert "[STILL_RUNNING]" in refused(run)


def test_an_unfinished_write_to_the_repository_is_refused(run):
    (run / "apply-pending.json").write_text("{}")
    assert "[APPLY_INDETERMINATE]" in refused(run)


def test_a_changed_original_test_is_refused(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER, original_test_hashes={"app.py": "0" * 64})
    assert "[START_CHANGED]" in refused(run)


def journal(run: Path, *rows: dict) -> None:
    folder = run / "worker/measurement-runs/a"
    folder.mkdir(parents=True, exist_ok=True)
    previous, lines = None, []
    for number, row in enumerate(rows, start=1):
        lines.append(json.dumps({**row, "sequence": number, "previous_hash": previous, "record_hash": f"h{number}"}))
        previous = f"h{number}"
    (folder / "events.jsonl").write_text("\n".join(lines) + "\n")


def live_tree(run: Path, files: dict[str, bytes]) -> Path:
    live = run / "worker/continuation-workspaces/a/repo"
    live.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (live / name).write_bytes(data)
    return live


def test_a_recorded_deletion_that_the_capture_leaves_out_is_carried(run):
    (run / "parent/logo.bin").write_bytes(b"\x00")
    (run / "parent/unseen.bin").write_bytes(b"\x01")
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    live_tree(run, {"app.py": b"VALUE = 2\n"})
    journal(run, {"kind": "action_receipt", "receipt": {"changed_files": [{"path": "logo.bin"}, {"path": "app.py"}]}})
    # unseen.bin is missing from the worker too, but no action removed it.
    assert derive(run).files == {"app.py": b"VALUE = 2\n", "logo.bin": None}


def test_an_unmarked_exit_copy_does_not_roll_back_newer_work(run):
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    capture(run, 2, {"app.py": b"VALUE = 3\n"})
    capture(run, 3, {"app.py": b"VALUE = 2\n"})
    (run / "worker/candidates/.retained-green-0001.json").write_text("{}")
    live = live_tree(run, {"app.py": b"VALUE = 3\n"})
    assert derive(run).files == {"app.py": b"VALUE = 3\n"}
    (live / "app.py").write_bytes(b"VALUE = 2\n")  # the model really went back to the passing step
    assert derive(run).files == {"app.py": b"VALUE = 2\n"}


def test_an_unlisted_deletion_does_not_bring_back_an_older_passing_step(run):
    (run / "parent/logo.bin").write_bytes(b"\x00")
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    capture(run, 2, {"app.py": b"VALUE = 3\n"})
    capture(run, 3, {"app.py": b"VALUE = 2\n"})
    (run / "worker/candidates/.retained-green-0001.json").write_text("{}")
    live_tree(run, {"app.py": b"VALUE = 3\n"})
    journal(run, {"kind": "action_receipt", "receipt": {"changed_files": [{"path": "logo.bin"}]}})
    assert derive(run).files == {"app.py": b"VALUE = 3\n", "logo.bin": None}


def test_host_checks_and_secret_files_never_enter_a_capsule(run):
    capture(run, 1, {"app.py": b"VALUE = 2\n", "tests/_witness/test_W_O1.py": b"hidden", ".env": b"KEY=1"})
    result = derive(run)
    assert set(result.files) == {"app.py"}
    assert "_witness" not in result.session_context and ".env" not in result.session_context


def continuation(tmp_path: Path) -> Path:
    raw = codec.encode({"app.py": b"VALUE = 5\n"})
    run = stopped_run(tmp_path, engine_source=OTHER, max_turns=6, continued_from={
        "turns_used": 2, "max_turns": 8, "capsule_sha256": hashlib.sha256(raw).hexdigest()})
    (run / codec.FILE_NAME).write_bytes(raw)
    return run


def test_a_continuation_stopped_before_its_restore_still_has_the_work_it_was_given(tmp_path):
    run = continuation(tmp_path)
    assert derive(run).files == {"app.py": b"VALUE = 5\n"}
    capture(run, 0, {"app.py": b"VALUE = 1\n"})
    assert derive(run).files == {"app.py": b"VALUE = 5\n"}
    # Once the restore happened, the later captures alone decide, so an undo stays undone.
    journal(run, {"kind": "run_capsule_restored"})
    assert derive(run).files == {}
    (run / codec.FILE_NAME).write_bytes(b"{}")
    journal(run, {"kind": "other"})
    assert "[CAPSULE_DAMAGED]" in refused(run)


def test_a_limit_for_the_whole_task_becomes_the_continuations_own():
    spec = {"continued_from": {"turns_used": 2}}
    assert run_capsule.own_limit(spec, 8) == 6
    assert run_capsule.own_limit(spec, 0) == 0 and run_capsule.own_limit(spec, None) is None
    assert run_capsule.own_limit({}, 8) == 8 and run_capsule.own_limit(None, 8) == 8
    with pytest.raises(ResumeRefused, match="STEP_LIMIT"):
        run_capsule.own_limit(spec, 2)


def started(run: Path, monkeypatch, **options):
    """The options the continuation would start with; the run itself is not started."""
    from stateframe import run_continuation

    seen = []
    monkeypatch.setattr(run_continuation.runner, "run", lambda options, printer: seen.append(options) or {})
    run_continuation.start(derive(run), endpoint=None, model=None, timeout_s=options.get("timeout_s"),
                           printer=lambda *_: None)
    return seen[0]


def test_the_time_that_was_left_is_the_time_the_continuation_gets(run, monkeypatch):
    reply(run, 1, {"content": "x"})
    left = run / "wire/0001.time-left.json"
    assert started(run, monkeypatch).timeout_s is None
    left.write_text('{"seconds_left": 40, "time_allowance_seconds": 60}')
    assert started(run, monkeypatch).timeout_s == 40
    left.write_text('{"seconds_left": 0, "time_allowance_seconds": 60}')
    with pytest.raises(ResumeRefused, match="TIME_LIMIT"):
        started(run, monkeypatch)
    assert started(run, monkeypatch, timeout_s=90).timeout_s == 90


def shell_at_start(run: Path, monkeypatch, server: str | None = None) -> tuple[object, dict[str, str], str]:
    """The continuation's options, the shell settings it starts under, and what it printed."""
    from stateframe import run_continuation

    seen, lines = [], []
    monkeypatch.setattr(run_continuation.runner, "run",
                        lambda options, printer: seen.append((options, dict(os.environ))) or {})
    before = dict(os.environ)
    run_continuation.start(derive(run), endpoint=server and Endpoint.from_args(server, "m", None), model=None, timeout_s=None, printer=lines.append)
    assert dict(os.environ) == before, "the caller's shell is given back"
    return (*seen[0], "\n".join(map(str, lines)))


def test_settings_from_the_first_shell_are_kept_and_todays_are_not_used(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER, environment={
        "STATEFRAME_CONTEXT_TOKENS": "32768", "STATEFRAME_EXEC_RPC_SECONDS": "90", "STATEFRAME_STRICT_TOOLS": "on",
        "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP": "7", "STATEFRAME_VIEW": "operational"}, environment_sources={
        "STATEFRAME_CONTEXT_TOKENS": "profile:r2hc3", "STATEFRAME_VIEW": "profile:r2hc3",
        "STATEFRAME_ZERO_PROGRESS_NUDGE_STEP": "ambient:STATEFRAME_ZERO_PROGRESS_NUDGE_STEP"})
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "131072")
    monkeypatch.setenv("STATEFRAME_PROMPT_BUDGET", "9000")
    monkeypatch.setenv("STATEFRAME_ENDPOINT", "http://127.0.0.1:9/v1")
    _, shell, printed = shell_at_start(run, monkeypatch)
    assert shell["STATEFRAME_CONTEXT_TOKENS"] == "32768" and "STATEFRAME_PROMPT_BUDGET" not in shell
    assert shell["STATEFRAME_EXEC_RPC_SECONDS"] == "90" and shell["STATEFRAME_ZERO_PROGRESS_NUDGE_STEP"] == "7"
    assert "STATEFRAME_VIEW" not in shell, "a value of the profile is not one of the user"
    assert shell["STATEFRAME_ENDPOINT"] == "http://127.0.0.1:9/v1", "where the server is today"
    assert "not used from your shell: STATEFRAME_CONTEXT_TOKENS, STATEFRAME_PROMPT_BUDGET" in printed
    # Names only: a value can hold a credential, and a printed line can end up in a log.
    assert not [value for value in ("131072", "9000", "32768") if value in printed]


def test_the_size_the_user_asked_for_is_kept_when_the_provider_limited_it(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER, environment={
        "STATEFRAME_CONTEXT_TOKENS": "16000", "STATEFRAME_PROMPT_BUDGET": "8000"},
        provider_context={"effective": 16000, "operator_sizing": {"STATEFRAME_CONTEXT_TOKENS": "32768"}})
    shell = shell_at_start(run, monkeypatch)[1]
    assert shell["STATEFRAME_CONTEXT_TOKENS"] == "32768" and "STATEFRAME_PROMPT_BUDGET" not in shell


def test_chosen_budgets_slot_target_log_level_and_source_tree_are_kept(tmp_path, monkeypatch):
    budgets = {"reasoning_budget_tokens": {"source": "cli", "value": 1024, "conflicts": []},
               "plain_reasoning_budget_tokens": {"source": "env", "value": 64, "conflicts": []},
               "spec_reasoning_budget_tokens": {"source": "profile", "value": 5, "conflicts": []},
               "summary_reasoning_budget_tokens": {"source": "default", "value": None, "conflicts": []}}
    run = stopped_run(tmp_path, engine_source=OTHER, reasoning_budgets=budgets, allow_source_tree=True,
                      prompt_cache_slot={"slot": 3, "selection": "explicit"},
                      environment={"STATEFRAME_LOG_LEVEL": "debug"},
                      environment_sources={"STATEFRAME_LOG_LEVEL": "cli:--log-level"})
    spec = json.loads((run / "spec.json").read_text())
    spec["public_row"]["named_target_path"] = "app.py"
    (run / "spec.json").write_text(json.dumps(spec))
    options = shell_at_start(run, monkeypatch)[0]
    assert options.reasoning_budget_tokens == 1024
    assert options._reasoning_budget_flags == {"--plain-reasoning-budget-tokens": 64}
    assert (options.slot, options.target, options.log_level, options.allow_source_tree) == (3, "app.py", "debug", True)
    # A slot number means nothing on another server.
    from stateframe import run_continuation
    moved = Endpoint.from_args("http://127.0.0.1:9/v1", "m", None)
    assert run_continuation._options(derive(run), moved, None).slot is None


def test_the_model_is_told_that_the_earlier_shell_is_gone(tmp_path, run):
    assert "installed packages, variables, working directory and background jobs" in derive(run).session_context
    off = stopped_run(tmp_path / "off", engine_source=OTHER, tool_settings=ToolSettings(shell="off").as_dict())
    assert "background jobs" not in derive(off).session_context


SMALL, LARGE = 16_384, 65_536


@pytest.mark.parametrize("today,moved,slot,size", [
    ("16384", True, None, "16384"),    # another server with smaller slots
    ("16384", False, SMALL, "16384"),  # the same server, restarted with smaller slots
    ("16384", False, LARGE, "65536"),  # the server still has room for the recorded size
    (None, True, SMALL, "65536")])     # nothing said today: the start then names the setting to use
def test_a_smaller_server_can_be_used(tmp_path, monkeypatch, today, moved, slot, size):
    run = stopped_run(tmp_path, engine_source=OTHER, environment={
        "STATEFRAME_CONTEXT_TOKENS": "65536", "STATEFRAME_HERO_OUTPUT_TOKENS": "30000"}, configuration={
        "environment": {"STATEFRAME_CONTEXT_TOKENS": "65536", "STATEFRAME_VIEW": "operational"}})
    monkeypatch.setattr(Endpoint, "get_slots", lambda *_, **__: slot and [{"n_ctx": slot}])
    if today:
        monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", today)
    options, shell, printed = shell_at_start(run, monkeypatch, "http://127.0.0.1:9/v1" if moved else None)
    assert shell["STATEFRAME_CONTEXT_TOKENS"] == size
    fits = size == "16384"
    assert ("STATEFRAME_HERO_OUTPUT_TOKENS" in shell) is not fits, "the sizes are taken together"
    assert ("so these come from your shell: STATEFRAME_CONTEXT_TOKENS" in printed) is fits
    assert ("are left out: STATEFRAME_HERO_OUTPUT_TOKENS" in printed) is fits
    assert options._configuration["environment"] == {
        "STATEFRAME_VIEW": "operational", **({} if fits else {"STATEFRAME_CONTEXT_TOKENS": "65536"})}


def resumed(run: Path, monkeypatch, **options) -> tuple[object, dict[str, str], str]:
    """The same as shell_at_start, but through resume itself, which applies a recorded settings file first."""
    seen, lines = [], []
    monkeypatch.setattr(runner, "run", lambda options, printer: seen.append((options, dict(os.environ))) or {})
    before = dict(os.environ)
    runner.resume_run(run, printer=lines.append, **options)
    assert dict(os.environ) == before
    return (*seen[0], "\n".join(map(str, lines)))


@pytest.mark.parametrize("named", [True, False], ids=["file names a size", "file names none"])
@pytest.mark.parametrize("server", ["http://127.0.0.1:9/v1", None], ids=["moved", "restarted"])
def test_a_smaller_server_can_be_used_by_a_run_with_a_settings_file(tmp_path, monkeypatch, named, server):
    size = {"STATEFRAME_CONTEXT_TOKENS": "65536"} if named else {}
    record = {"files": {}, "environment": {**size, "STATEFRAME_VIEW": "operational"},
              "unset": [] if named else ["STATEFRAME_CONTEXT_TOKENS"]}
    run = stopped_run(tmp_path, engine_source=OTHER, environment=size, configuration=record)
    monkeypatch.setattr(Endpoint, "get_slots", lambda *_, **__: [{"n_ctx": SMALL}])
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", "16384")
    options, shell, printed = resumed(run, monkeypatch, endpoint_url=server)
    assert shell["STATEFRAME_CONTEXT_TOKENS"] == "16384" and "come from your shell: STATEFRAME_CONTEXT_TOKENS" in printed
    assert "not used from your shell" not in printed
    assert options._configuration["environment"] == {"STATEFRAME_VIEW": "operational"}


@pytest.mark.parametrize("recorded,today,sizes,left_out", [
    ({"CONTEXT_TOKENS": "65536", "PROMPT_BUDGET": "9000"}, {"CONTEXT_TOKENS": "32768"}, ("32768", "9000"), ""),
    ({"CONTEXT_TOKENS": "65536", "PROMPT_BUDGET": "40000"}, {"CONTEXT_TOKENS": "32768"}, ("32768", None),
     "left out: STATEFRAME_PROMPT_BUDGET"),
    ({"CONTEXT_TOKENS": "32768"}, {"PROMPT_BUDGET": "20000"}, ("32768", "20000"), ""),
    ({"CONTEXT_TOKENS": "32768", "PROMPT_BUDGET": "9000"}, {"CONTEXT_TOKENS": "65536", "PROMPT_BUDGET": "20000"},
     ("65536", "20000"), "")])
def test_a_tighter_recorded_limit_stays_on_another_server(tmp_path, monkeypatch, recorded, today, sizes, left_out):
    run = stopped_run(tmp_path, engine_source=OTHER, environment={f"STATEFRAME_{k}": v for k, v in recorded.items()})
    for name, value in today.items():
        monkeypatch.setenv(f"STATEFRAME_{name}", value)
    _, shell, printed = resumed(run, monkeypatch, endpoint_url="http://127.0.0.1:9/v1")
    assert (shell.get("STATEFRAME_CONTEXT_TOKENS"), shell.get("STATEFRAME_PROMPT_BUDGET")) == sizes
    assert left_out in printed and ("left out" in printed) is bool(left_out)


@pytest.mark.parametrize("slot,today", [(131_072, "131072"), (98_304, "65536")])
def test_the_size_in_use_is_compared_with_the_slot(tmp_path, monkeypatch, slot, today):
    """A set size has to be that of the slot, also when it came from the profile, so another slot needs today's."""
    monkeypatch.setattr(Endpoint, "get_slots", lambda *_, **__: [{"n_ctx": slot}])
    monkeypatch.setenv("STATEFRAME_CONTEXT_TOKENS", today)
    run = stopped_run(tmp_path, engine_source=OTHER, environment={"STATEFRAME_CONTEXT_TOKENS": "98304"},
                      shell_settings=[])
    shell = resumed(run, monkeypatch)[1]
    assert shell.get("STATEFRAME_CONTEXT_TOKENS") == (today if slot != 98_304 else None)


def test_a_setting_about_the_old_server_is_named_when_it_is_left_out(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER, environment={"STATEFRAME_PROMPT_CACHE_UNPINNED": "on"},
                      environment_sources={"STATEFRAME_PROMPT_CACHE_UNPINNED": "ambient:STATEFRAME_PROMPT_CACHE_UNPINNED"})
    assert resumed(run, monkeypatch)[1]["STATEFRAME_PROMPT_CACHE_UNPINNED"] == "on"
    _, shell, printed = resumed(run, monkeypatch, endpoint_url="http://127.0.0.1:9/v1")
    assert "STATEFRAME_PROMPT_CACHE_UNPINNED" not in shell
    assert "left out: STATEFRAME_PROMPT_CACHE_UNPINNED" in printed


def test_no_per_step_model_joins_from_todays_shell_or_file(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".stateframe").mkdir(parents=True)
    (home / ".stateframe/routes.toml").write_text('schema = "stateframe-routes/1"\n[roles.read]\nmodel = "other"\nendpoint = "http://127.0.0.1:7/v1"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STATEFRAME_ROUTE_EDIT_MODEL", "third")
    options = shell_at_start(stopped_run(tmp_path / "r", engine_source=OTHER), monkeypatch)[0]
    assert not runner._resolve_routes(options).active
    options._capsule = None
    assert runner._resolve_routes(options).active, "an ordinary run does use them"


def test_settings_recorded_beside_the_environment_are_kept(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER, best_checkpoint="off", schedule_witness="on")
    monkeypatch.setenv("STATEFRAME_BEST_CHECKPOINT", "on")
    monkeypatch.setenv("STATEFRAME_KEEP_RUN_ENV", "on")
    monkeypatch.setenv("STATEFRAME_ENV_SEED_MAX_GB", "3")
    _, shell, printed = shell_at_start(run, monkeypatch)
    assert shell["STATEFRAME_BEST_CHECKPOINT"] == "off" and shell["STATEFRAME_SCHEDULE_WITNESS"] == "on"
    assert shell["STATEFRAME_KEEP_RUN_ENV"] == "on" and shell["STATEFRAME_ENV_SEED_MAX_GB"] == "3"
    assert "KEEP_RUN_ENV" not in printed


def test_a_value_this_release_refuses_is_left_out_and_named(tmp_path, monkeypatch):
    names = {"STATEFRAME_VISIBLE_REFRESH": "loud", "STATEFRAME_GONE_SETTING": "secret-1", "STATEFRAME_TASK_HIERARCHY": "on"}
    run = stopped_run(tmp_path, engine_source=OTHER, environment=names,
                      environment_sources={name: f"ambient:{name}" for name in names},
                      reasoning_budgets={"old_budget_tokens": {"source": "cli", "value": 5, "conflicts": []}})
    options, shell, printed = shell_at_start(run, monkeypatch)
    assert shell["STATEFRAME_TASK_HIERARCHY"] == "on"
    assert "STATEFRAME_VISIBLE_REFRESH" not in shell and "STATEFRAME_GONE_SETTING" not in shell
    assert "left out: STATEFRAME_GONE_SETTING, STATEFRAME_VISIBLE_REFRESH, old_budget_tokens" in printed
    assert "loud" not in printed and "secret-1" not in printed and not options._reasoning_budget_flags


@pytest.mark.parametrize("marks", [{}, {"shell_settings": []}])
def test_a_run_with_default_sizes_carries_none(tmp_path, monkeypatch, marks):
    sizes = {"STATEFRAME_HERO_MIN_OUTPUT_TOKENS": str(runner.DEFAULT_HERO_MIN_OUTPUT_TOKENS)}
    run = stopped_run(tmp_path, engine_source=OTHER, environment=sizes, **marks)
    assert not [name for name in shell_at_start(run, monkeypatch)[1] if name in runner.UNMARKED_SHELL_SETTINGS]


def test_a_marked_size_is_kept_even_when_it_is_a_default_today(tmp_path, monkeypatch):
    size = {"STATEFRAME_HERO_MIN_OUTPUT_TOKENS": str(runner.DEFAULT_HERO_MIN_OUTPUT_TOKENS)}
    run = stopped_run(tmp_path, engine_source=OTHER, environment={**size, "STATEFRAME_PLAIN_WALL_S": "5"},
                      shell_settings=list(size))
    shell = shell_at_start(run, monkeypatch)[1]
    assert size.items() <= shell.items() and "STATEFRAME_PLAIN_WALL_S" not in shell


def test_a_repository_that_already_moved_on_is_not_written_to(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER, in_place=True)
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_bytes(b"VALUE = 1\n")
    assert started(run, monkeypatch).in_place is True
    (repo / "app.py").write_bytes(b"VALUE = 2\n")
    assert started(run, monkeypatch).in_place is False


def test_the_files_a_custom_check_reads_stay_declared(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER, runner_kind="generic", check_cmd="./verify",
                      test_cmd="./verify", public_row={"msg": "x", "declared_check_files": ["golden.json"]})
    options = started(run, monkeypatch)
    assert options.checks == ["golden.json"] and options.check_cmd == "./verify" and options.test_cmd is None


@pytest.mark.parametrize("profile,kept", [("hosted", False), ("/home/me/mine.json", True)])
def test_only_the_users_own_profile_snapshot_is_kept(tmp_path, monkeypatch, profile, kept):
    record = {"values": {}, "environment": {}, "profile": {"switches": {}}}
    run = stopped_run(tmp_path, engine_source=OTHER, profile=profile, configuration=record)
    assert ("profile" in started(run, monkeypatch)._configuration) is kept


def reply(run: Path, index: int, message: dict, tools: tuple[str, ...] = ("read", "done")) -> None:
    wire = run / "wire"
    wire.mkdir(exist_ok=True)
    (wire / f"{index:04d}.request.json").write_text(json.dumps(
        {"tools": [{"function": {"name": name}} for name in tools]}))
    (wire / f"{index:04d}.response.json").write_text(json.dumps({"choices": [{"message": message}]}))


def test_the_turns_used_leave_out_side_calls_and_count_against_the_limit(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER, max_turns=3)
    call = {"function": {"name": "read", "arguments": '{"path": "app.py"}'}}
    reply(run, 1, {"content": "Next: fix the parser.", "tool_calls": [call]})
    reply(run, 2, {"content": "a side call"}, tools=("submit_requirements",))
    reply(run, 3, {"content": "", "tool_calls": [call]})
    result = derive(run)
    assert (result.turns_used, result.max_turns) == (2, 3)
    assert "read app.py" in result.session_context and "Next: fix the parser." in result.session_context
    assert "a side call" not in result.session_context
    assert "[STEP_LIMIT]" in refused(run, max_turns=2)
    assert derive(run, max_turns=0).max_turns == 0


def test_a_second_continuation_adds_up_the_turns(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER, max_turns=6, continued_from={"turns_used": 2, "max_turns": 8})
    journal(run, {"kind": "run_capsule_restored"})
    reply(run, 1, {"content": "x"})
    result = derive(run)
    assert (result.turns_used, result.max_turns) == (3, 8)


def test_a_resume_stopped_in_mid_replay_gives_the_older_attempts_newer_work(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER, resume={
        "previous_attempt": "/moved/attempts/1", "tape": ["first", "second"]})
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    old = run / "attempts/1"
    old.mkdir(parents=True)
    spec = json.loads((run / "spec.json").read_text())
    (old / "spec.json").write_text(json.dumps({key: value for key, value in spec.items() if key != "resume"}))
    capture(old, 1, {"app.py": b"VALUE = 7\n"})
    assert derive(run).files == {"app.py": b"VALUE = 7\n"}
    (run / "sends.jsonl").write_text('{"replayed": true}\n' * 2)
    assert derive(run).files == {"app.py": b"VALUE = 2\n"}


def test_turns_before_a_restored_checkpoint_are_counted_once(tmp_path):
    """A checkpoint restore puts the earlier exchanges back in wire/, so the attempt holds the whole history."""
    run = stopped_run(tmp_path, engine_source=OTHER, resume={
        "attempt": 2, "previous_attempt": "/x/attempts/1", "tape": ["a", "b", "c"],
        "checkpoint": {"dir": "x", "sends": 2, "tail": 1, "pending": None}})
    (run / "sends.jsonl").write_text('{}\n{}\n{"replayed": true}\n{}\n')
    (run / "engine.log").write_text('[sf] {"kind":"checkpoint_verified","send":3,"replayed":1}\n')
    (run / "worker").mkdir(exist_ok=True)
    old = run / "attempts/1"
    old.mkdir(parents=True)
    spec = json.loads((run / "spec.json").read_text())
    (old / "spec.json").write_text(json.dumps({key: value for key, value in spec.items() if key != "resume"}))
    for index in (1, 2, 3):
        reply(old, index, {"content": f"turn {index}"})
        reply(run, index, {"content": f"turn {index}"})
    reply(run, 4, {"content": "turn 4"})
    assert derive(run).turns_used == 4


def test_a_resume_that_started_over_holds_its_own_newest_work(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER, resume={
        "previous_attempt": "/gone/attempts/1", "tape": [], "restart_live": True})
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    assert derive(run).files == {"app.py": b"VALUE = 2\n"}


def test_continuation_directories_never_collide(run):
    first = run_capsule.continuation_dir(run)
    assert first.name == "run-continued"
    first.mkdir()
    assert run_capsule.continuation_dir(run).name == "run-continued-2"


def test_a_missing_run_is_left_to_the_usual_refusal(tmp_path):
    assert run_capsule.read_spec(tmp_path) is None
    with pytest.raises(ResumeRefused, match="not a stateframe run directory"):
        runner.resume_run(tmp_path)


def test_the_file_format_round_trips_and_ignores_added_fields():
    files = {"a.py": b"\x00\xff", "gone.py": None}
    raw = codec.encode(files, source_run="x")
    assert codec.decode(raw) == files
    record = json.loads(raw)
    assert codec.decode(json.dumps({**record, "added_later": 1}).encode()) == files


@pytest.mark.parametrize("change", [
    {"schema": "stateframe-run-capsule/2"}, {"files": []}, {"files": {"../a": None}},
    {"files": {"a": {"base64": "eA==", "sha256": "0" * 64}}}, {"files": {"a": {"base64": "%", "sha256": ""}}}])
def test_a_wrong_or_newer_format_is_refused(change):
    record = json.loads(codec.encode({"a": b"x"}))
    with pytest.raises(codec.CapsuleError):
        codec.decode(json.dumps({**record, **change}).encode())


def test_the_engine_refuses_a_capsule_the_run_does_not_name(tmp_path):
    (tmp_path / codec.FILE_NAME).write_bytes(codec.encode({"a": b"x"}))
    with pytest.raises(codec.CapsuleError, match="changed"):
        codec.configure(tmp_path, "0" * 64)


def test_a_link_in_the_worker_is_never_written_through(tmp_path):
    outside, root = tmp_path / "outside", tmp_path / "root"
    outside.mkdir()
    root.mkdir()
    (root / "pkg").symlink_to(outside)
    with pytest.raises(codec.CapsuleError, match="link"):
        codec.destinations(root, {"pkg/a.py": b"1"})


def _continuation(run: Path, name: str, of: Path, seed: str | None = None) -> Path:
    folder = run.parent / name
    folder.mkdir()
    seed = seed or (f"seed of {of.name}" if "-continued" in of.name else SEED)
    (folder / "spec.json").write_text(json.dumps({
        "schema": "stateframe-run/1", "run_identity_seed": f"seed of {name}",
        "continued_from": {"run": str(of), "run_identity_seed": seed}}))
    return folder


def test_resuming_again_follows_the_newest_continuation(tmp_path):
    run = stopped_run(tmp_path)
    assert run_capsule.newest_continuation(run) == run
    first = _continuation(run, "run-continued", run)
    second = _continuation(run, "run-continued-2", first)
    assert run_capsule.newest_continuation(run) == run_capsule.newest_continuation(first) == second
    # A folder that only looks like one, or has no readable record, is not followed.
    (run.parent / "run-continued-3").mkdir()
    (run.parent / "another").mkdir()
    _continuation(run, "run-continued-4", run.parent / "another")
    assert run_capsule.newest_continuation(run) == second


def test_a_missing_link_does_not_hide_newer_work(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", run)
    second = _continuation(run, "run-continued-2", first)
    third = _continuation(run, "run-continued-3", second)
    shutil.rmtree(first)
    with pytest.raises(ResumeRefused, match="CONTINUATION_MISSING") as refusal:
        run_capsule.newest_continuation(run)
    assert str(third) in str(refusal.value) and "run-continued, which" in str(refusal.value)
    # Every run after the gap can still be resumed by its own path.
    assert run_capsule.newest_continuation(second) == run_capsule.newest_continuation(third) == third


def _reused(folder: Path) -> None:
    """The user deleted this run and started another task in a folder of the same name."""
    (folder / "spec.json").write_text(json.dumps({"schema": "stateframe-run/1", "run_identity_seed": "another task"}))


def test_a_reused_name_does_not_lead_to_the_older_task(tmp_path):
    run = stopped_run(tmp_path)
    old = _continuation(run, "run-continued", run)
    newer = _continuation(run, "run-continued-2", old)
    before = tree(old)
    _reused(run)
    lines: list[str] = []
    assert run_capsule.newest_continuation(run, lines.append) == run
    assert lines == [f"not following {old}: it continues another run that was in {run} before"]
    assert run_capsule.newest_continuation(old) == newer, "the older task can still be resumed by its own path"
    assert run_capsule.continuation_dir(run).name == "run-continued-3"
    third = _continuation(run, "run-continued-3", run, seed="another task")
    assert run_capsule.newest_continuation(run) == third and tree(old) == before


def test_a_reused_name_in_the_middle_of_a_chain_is_not_followed_further(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", run)
    second = _continuation(run, "run-continued-2", first)
    _reused(first)
    lines: list[str] = []
    assert run_capsule.newest_continuation(first, lines.append) == first
    assert lines == [f"not following {second}: it continues another run that was in {first} before"]
    assert run_capsule.newest_continuation(run, lines.append) == run and len(lines) == 2
    assert run_capsule.newest_continuation(second) == second
    assert run_capsule.continuation_dir(first).name == "run-continued-3"


def test_a_new_continuation_never_fills_a_gap(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", run)
    second = _continuation(run, "run-continued-2", first)
    shutil.rmtree(first)
    assert run_capsule.continuation_dir(run).name == run_capsule.continuation_dir(second).name == "run-continued-3"
    (run.parent / "run-continued-11").symlink_to("nowhere")
    assert run_capsule.continuation_dir(run).name == "run-continued-12"


def test_the_advice_for_a_damaged_link_leads_to_the_newest_work(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", run)
    (first / "spec.json").write_text("{")
    with pytest.raises(ResumeRefused, match="goes on without its work"):
        run_capsule.newest_continuation(run)
    second = _continuation(run, "run-continued-2", first)
    with pytest.raises(ResumeRefused, match="by its own path") as refusal:
        run_capsule.newest_continuation(run)
    assert str(second) in str(refusal.value)
    assert run_capsule.newest_continuation(second) == second, "the advice works"
    first.rename(tmp_path / "elsewhere")  # moving the damaged folder away does not hide it either
    with pytest.raises(ResumeRefused, match="CONTINUATION_MISSING"):
        run_capsule.newest_continuation(run)


def test_a_damaged_record_of_the_named_run_does_not_hide_its_continuation(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", run)
    (run / "spec.json").write_text("{")
    lines: list[str] = []
    assert run_capsule.newest_continuation(run, lines.append) == first and lines == []


def test_a_moved_chain_is_still_followed_and_a_loop_ends(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", Path("/elsewhere/run"))
    assert run_capsule.newest_continuation(run) == first
    _continuation(run, "run-continued-2", first)
    (first / "spec.json").write_text(json.dumps(
        {"schema": "stateframe-run/1", "run_identity_seed": "seed of run-continued", "continued_from": {
            "run": str(run.parent / "run-continued-2"), "run_identity_seed": "seed of run-continued-2"}}))
    assert run_capsule.newest_continuation(first).name in {"run-continued", "run-continued-2"}


def test_a_continuation_of_a_continuation_keeps_a_short_name(tmp_path):
    run = stopped_run(tmp_path)
    first = _continuation(run, "run-continued", run)
    assert run_capsule.continuation_dir(first).name == "run-continued-2"


def test_the_note_leaves_out_commands_that_only_work_inside_the_stopped_run(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER)
    for index, command in enumerate((
            "cd /run/worker/continuation-workspaces/1/repo && pytest", "pytest tests/_witness/test_a.py", "pytest -q"), 1):
        reply(run, index, {"tool_calls": [{"function": {
            "name": "shell", "arguments": json.dumps({"command": command})}}]})
    journal(run, *[{"kind": "native_batch_call_receipt", "tool_call_id": f"native_a_{index}"} for index in range(3)])  # the engine recorded that no command changed a file
    context = derive(run).session_context
    assert "shell pytest -q" in context
    assert "_witness" not in context and "/run/worker" not in context


def test_an_import_that_already_failed_on_the_starting_files_is_not_held_against_the_run(tmp_path, monkeypatch):
    import kernel_run_capsule as engine_codec
    import kernel_ship_tree_smoke as smoke

    def outcome(root: str, status: str, *failures: tuple[str, str]) -> smoke.ShipTreeSmokeResult:
        return smoke.ShipTreeSmokeResult(
            status, ("old.py", "new.py"), failures, digest_format=smoke.TREE_DIGEST_FORMAT,
            dependency_identity=root, environment_identity=root, resolver_identity=root,
            declared_scope=("old.py", "new.py"), probe_complete=True)

    old = ("old.py", "ModuleNotFoundError: No module named 'absent'")
    new = ("new.py", "ModuleNotFoundError: No module named 'other'")
    published, asked = [], []
    runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda *args, **fields: None),
                              _publish_ship_tree_smoke=published.append)
    monkeypatch.setattr(engine_codec, "_start_files", tmp_path)
    monkeypatch.setattr(smoke, "run_smoke", lambda root, paths: asked.append(root) or outcome("start", "FAIL", old))
    runtime.ship_tree_smoke = lambda: outcome("now", "PASS")
    engine_codec._check_imports(runtime)
    assert not asked and not published, "files that import need no comparison"
    runtime.ship_tree_smoke = lambda: outcome("now", "FAIL", old, new)
    engine_codec._check_imports(runtime)
    assert asked == [tmp_path] and published[-1].status == "FAIL"
    assert published[-1].failures == (new,) and published[-1].environment == (old,)
    runtime.ship_tree_smoke = lambda: outcome("now", "FAIL", old)
    engine_codec._check_imports(runtime)
    assert published[-1].status == "ENVIRONMENT"


def test_an_empty_capsule_is_recorded_as_restored(tmp_path):
    raw, events = codec.encode({}), []
    run = stopped_run(tmp_path)
    (run / codec.FILE_NAME).write_bytes(raw)
    runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda kind, **fields: events.append(kind)))
    codec.configure(run, hashlib.sha256(raw).hexdigest())
    assert codec.restore(run / "parent", runtime, None, set(), None) == (None, ())
    assert events == ["run_capsule_restored"]
    codec.restore(run / "parent", runtime, None, set(), None)
    assert events == ["run_capsule_restored"], "an ordinary run and a second call restore nothing"


@pytest.mark.parametrize("recorded", [True, False], ids=["restored", "no_record"])
def test_work_done_after_an_empty_capsule_is_not_lost(tmp_path, recorded):
    raw = codec.encode({})
    run = stopped_run(tmp_path, engine_source=OTHER, continued_from={
        "run": "/x/run", "turns_used": 2, "max_turns": 0, "capsule_sha256": hashlib.sha256(raw).hexdigest()})
    (run / codec.FILE_NAME).write_bytes(raw)
    capture(run, 5, {"app.py": b"VALUE = 99\n"})
    if recorded:
        journal(run, {"kind": "run_capsule_restored"})
    assert derive(run).files == {"app.py": b"VALUE = 99\n"}


def _moved_continuation(tmp_path: Path) -> tuple[Path, Path]:
    run = stopped_run(tmp_path, chat_url="http://127.0.0.1:1111/v1/chat/completions", model="first")
    newer = _continuation(run, f"{run.name}-continued", run)
    spec = json.loads((run / "spec.json").read_text())
    spec.update(chat_url="http://127.0.0.1:2222/v1/chat/completions", model="second", engine_source=OTHER,
                continued_from={"run": str(run), "run_identity_seed": SEED, "turns_used": 0, "max_turns": 0})
    (newer / "spec.json").write_text(json.dumps(spec))
    (newer / "parent").mkdir()
    (newer / "parent/app.py").write_bytes((run / "parent/app.py").read_bytes())
    journal(newer, {"kind": "run_capsule_restored"})
    return run, newer


@pytest.mark.parametrize("options", [{"api_key_env": "SECOND_KEY"}, {"model": "renamed", "api_key_env": "SECOND_KEY"}],
                         ids=["key", "key_and_model"])
def test_a_key_goes_to_the_server_of_the_run_that_is_continued(tmp_path, monkeypatch, options):
    run, _ = _moved_continuation(tmp_path)
    monkeypatch.setenv("SECOND_KEY", "not-a-real-key")
    used = []
    monkeypatch.setattr(run_continuation.runner, "run", lambda started, printer: used.append(started.endpoint) or {})
    runner.resume_run(run, printer=lambda line: None, **options)
    assert used[0].chat_url.startswith("http://127.0.0.1:2222/")
    assert used[0].api_key_env == "SECOND_KEY" and used[0].model == options.get("model", "second")


@pytest.mark.parametrize("files, deleted, named", [
    ({"pkg.py/__init__.py": b"1"}, ("pkg.py",), "pkg.py"), ({"conf": b"2"}, ("conf/deep/a.py",), "conf")],
    ids=["directory_for_file", "file_for_directory"])
def test_a_file_and_directory_swap_is_refused_before_a_new_run_exists(tmp_path, files, deleted, named):
    run = stopped_run(tmp_path, engine_source=OTHER)
    (run / "parent/pkg.py").write_bytes(b"x")
    (run / "parent/conf/deep").mkdir(parents=True)
    (run / "parent/conf/deep/a.py").write_bytes(b"x")
    capture(run, 1, files, deleted=deleted)
    message = refused(run)
    assert "[FILE_AND_DIRECTORY]" in message and f"({named})" in message and str(run / "workspace") in message


def test_restore_can_swap_a_file_and_a_directory(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER)
    (run / "parent/pkg.py").write_bytes(b"x")
    (run / "parent/conf/deep").mkdir(parents=True)
    (run / "parent/conf/deep/a.py").write_bytes(b"x")
    runtime, _ = _restoring(monkeypatch, run, {
        "pkg.py": None, "pkg.py/__init__.py": b"1", "conf/deep/a.py": None, "conf": b"2"})
    root = run / "parent"
    codec.restore(root, runtime, SimpleNamespace(receipt=lambda *a, **k: None), set(), None)
    assert (root / "pkg.py/__init__.py").read_bytes() == b"1" and (root / "conf").read_bytes() == b"2"


@pytest.mark.parametrize("files", [{"app.py/x.py": b"1"}, {"new": b"1", "new/x.py": b"2"}, {"conf": b"1"}],
                         ids=["under_a_kept_file", "file_and_directory", "over_a_kept_directory"])
def test_files_that_cannot_be_put_in_place_are_refused_before_a_new_run_exists(tmp_path, files):
    run = stopped_run(tmp_path, engine_source=OTHER)
    (run / "parent/conf").mkdir()
    (run / "parent/conf/a.py").write_bytes(b"x")
    capture(run, 1, files)
    with pytest.raises(ResumeRefused, match="UNSAFE_PATH"):
        derive(run)


@pytest.mark.parametrize("sign", ["final.diff", "summary.json"])
def test_missing_saved_steps_are_refused_when_the_run_changed_files(tmp_path, sign):
    run = stopped_run(tmp_path, engine_source=OTHER)
    assert derive(run).files == {}
    (run / sign).write_text("--- a\n" if sign == "final.diff" else json.dumps({"files_changed": ["app.py"]}))
    with pytest.raises(ResumeRefused, match="CAPTURE_MISSING"):
        derive(run)


def test_a_limit_raised_in_place_is_remembered_after_an_upgrade(tmp_path):
    # Started with 8 turns in all, 2 of them used; then raised in place to 20 in all, so 18 are its own.
    run = stopped_run(tmp_path, engine_source=OTHER, max_turns=18,
                      continued_from={"run": "/x/run", "turns_used": 2, "max_turns": 8})
    journal(run, {"kind": "run_capsule_restored"})
    for index in range(1, 11):
        reply(run, index, {"content": "turn"})
    capsule = derive(run)
    assert (capsule.turns_used, capsule.max_turns) == (12, 20)


def test_an_odd_test_name_and_a_damaged_journal_are_refusals(tmp_path):
    run = stopped_run(tmp_path / "a", engine_source=OTHER, original_test_hashes={"../x": "0" * 64})
    with pytest.raises(ResumeRefused, match="UNSAFE_PATH"):
        derive(run)
    run = stopped_run(tmp_path / "b", engine_source=OTHER)
    folder = run / "worker/measurement-runs/a"
    folder.mkdir(parents=True)
    (folder / "events.jsonl.xz").write_bytes(b"\xfd7zXZ\x00not really compressed")
    with pytest.raises(ResumeRefused, match="JOURNAL_DAMAGED"):
        derive(run)


def test_unreadable_newer_steps_are_counted_and_said(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER)
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    for index in (2, 3, 4):
        capture(run, index, {"app.py": b"later"}).write_text("{")
    capsule = derive(run)
    assert capsule.unreadable == 3 and capsule.files == {"app.py": b"VALUE = 2\n"}
    assert "last_step_was_interrupted" in capsule.session_context
    lines: list[str] = []
    monkeypatch.setattr(run_continuation.runner, "run", lambda started, printer: {})
    run_continuation.start(capsule, endpoint=None, model=None, timeout_s=None, printer=lines.append)
    assert any("3 newer saved steps could not be read" in line for line in lines), lines
    assert not any("middle of a step" in line for line in lines)


def _receipt(*names: str, **fields) -> dict:
    return {"kind": "action_receipt", "receipt": {"changed_files": [{"path": name} for name in names], **fields}}


MOVED = {"one_step": [_receipt("old.py", "new.py", effects=[{"path": "old.py", "change": "delete"},
                                                           {"path": "new.py", "change": "create"}])],
         "two_steps": [_receipt("new.py"), _receipt("old.py")]}


@pytest.mark.parametrize("how", MOVED)
@pytest.mark.parametrize("unreadable", [False, True], ids=["not_captured", "capture_unreadable"])
def test_a_file_moved_after_the_saved_step_never_vanishes(run, how, unreadable):
    (run / "parent/old.py").write_bytes(b"work\n")
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    if unreadable:
        capture(run, 2, {"new.py": b"work\n"}).write_text("{")
    live_tree(run, {"app.py": b"VALUE = 2\n", "new.py": b"work\n"})
    journal(run, *MOVED[how])
    capsule = derive(run)
    assert capsule.files == {"app.py": b"VALUE = 2\n"}, "old.py stays while its new name is unknown"
    assert capsule.kept_deletions == ("old.py",) and capsule.unfinished
    assert "files_it_may_have_deleted_or_moved" in capsule.session_context
    lines: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_continuation.runner, "run", lambda started, printer: {})
        run_continuation.start(capsule, endpoint=None, model=None, timeout_s=None, printer=lines.append)
    assert any("kept old.py" in line for line in lines), lines


def test_new_work_in_the_worker_marks_the_step_as_interrupted(run):
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    live_tree(run, {"app.py": b"VALUE = 2\n", "new.py": b"work\n"})
    assert not derive(run).unfinished, "a file no action made may be a check of the host"
    journal(run, _receipt("new.py"))
    assert derive(run).unfinished


@pytest.mark.parametrize("trees", [0, 2])
@pytest.mark.parametrize("receipt", [_receipt("old.py", intent="file_delete old.py"),
                                     _receipt("old.py", "new.py", intent="file_move old.py"),
                                     _receipt("old.py", effects=[{"path": "old.py", "change": "delete"}])],
                         ids=["file_delete", "file_move", "shell"])
def test_a_deletion_that_cannot_be_checked_is_named(tmp_path, trees, receipt):
    run = stopped_run(tmp_path, engine_source=OTHER)
    for name in ("old.py", "back.py"):
        (run / "parent" / name).write_bytes(b"x")
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    for index in range(trees):
        (run / f"worker/continuation-workspaces/{index}/repo").mkdir(parents=True)
    journal(run, receipt, _receipt("back.py", intent="file_delete back.py"), _receipt("back.py", intent="file_create back.py"))
    capsule = derive(run)
    assert capsule.files == {"app.py": b"VALUE = 2\n"} and capsule.kept_deletions == ("old.py",)
    assert capsule.unfinished


@pytest.mark.parametrize("content", ["{", "[]", ""])
def test_a_continuation_with_an_unreadable_record_is_named_not_skipped(tmp_path, content):
    run = stopped_run(tmp_path)
    folder = _continuation(run, "run-continued", run)
    (folder / "spec.json").write_text(content)
    with pytest.raises(ResumeRefused, match="run-continued may hold newer work"):
        run_capsule.newest_continuation(run)


@pytest.mark.parametrize("planted", ["run-continued", "spec.json"])
def test_a_continuation_that_another_user_made_is_not_followed(tmp_path, monkeypatch, planted):
    run = stopped_run(tmp_path)
    folder = _continuation(run, "run-continued", run)
    real = Path.lstat

    def lstat(path):
        info = real(path)
        other = path.name == planted
        return SimpleNamespace(st_mode=info.st_mode, st_uid=info.st_uid + 1) if other else info
    monkeypatch.setattr(Path, "lstat", lstat)
    lines: list[str] = []
    assert run_capsule.newest_continuation(run, lines.append) == run
    assert lines == [f"ignoring {folder}: it belongs to another user"]
    (folder / "spec.json").write_text("{")
    assert run_capsule.newest_continuation(run) == run, "it cannot block a resume either"


def test_an_administrator_follows_the_continuations_of_the_owner(tmp_path, monkeypatch):
    run = stopped_run(tmp_path)
    folder = _continuation(run, "run-continued", run)
    monkeypatch.setattr(run_capsule.os, "geteuid", lambda: run.stat().st_uid + 1)
    assert run_capsule.newest_continuation(run) == folder


def test_a_folder_that_cannot_be_listed_does_not_stop_a_resume(tmp_path, monkeypatch):
    run = stopped_run(tmp_path)

    def denied(path):
        raise PermissionError(13, "Permission denied", str(path))
    monkeypatch.setattr(Path, "iterdir", denied)
    assert run_capsule.newest_continuation(run) == run
    monkeypatch.undo()
    missing = tmp_path / "gone" / "run"
    assert run_capsule.newest_continuation(missing) == missing


@pytest.mark.parametrize("change", ["continued", "resumed_in_place"])
def test_a_resume_that_lost_the_race_for_the_lock_refuses(tmp_path, monkeypatch, change):
    run = stopped_run(tmp_path, engine_source=OTHER)
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    take = runner.resume_module.hold_run_lock

    def after_another_resume(folder):
        if change == "continued":
            _continuation(run, "run-continued", run)
        else:
            spec = json.loads((run / "spec.json").read_text())
            (run / "spec.json").write_text(json.dumps({**spec, "resume": {"attempt": 2}}))
        return take(folder)
    monkeypatch.setattr(runner.resume_module, "hold_run_lock", after_another_resume)
    monkeypatch.setattr(run_continuation.runner, "run", lambda started, printer: pytest.fail("a second continuation"))
    with pytest.raises(ResumeRefused, match="another resume of this run started meanwhile"):
        runner.resume_run(run, printer=lambda line: None)


def test_missing_steps_name_the_copy_and_leave_the_old_advice_in_place(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER)
    (run / "workspace").mkdir(exist_ok=True)
    (run / "final.diff").write_text("--- a\n")
    with pytest.raises(ResumeRefused, match="CAPTURE_MISSING") as refusal:
        derive(run)
    assert str(run / "workspace") in str(refusal.value)
    # Same release: no saved step, so the check of workspace/ lists the files to copy.
    assert run_capsule.saved_step(run, run_capsule.read_spec(run)) == {}


@pytest.mark.parametrize("timing, given", [({"time_allowance_seconds": 3600.0}, 3600.0), ({}, 45.0),
                                           ({"time_allowance_seconds": 3600.0, "seconds_left": 70.0}, 70.0)])
def test_the_newest_time_limit_wins(tmp_path, monkeypatch, timing, given):
    run = stopped_run(tmp_path, engine_source=OTHER,
                      continued_from={"run": "/x/run", "turns_used": 1, "max_turns": 0, "seconds_left": 45.0})
    journal(run, {"kind": "run_capsule_restored"})
    used = []
    monkeypatch.setattr(run_continuation.runner, "run", lambda started, printer: used.append(started.timeout_s) or {})
    run_continuation.start(replace(derive(run), timing=timing), endpoint=None, model=None, timeout_s=None,
                           printer=lambda line: None)
    assert used == [given]


def _restoring(monkeypatch, run: Path, files: dict[str, bytes | None]) -> tuple[SimpleNamespace, list[str]]:
    raw, events = codec.encode(files), []
    (run / codec.FILE_NAME).write_bytes(raw)
    monkeypatch.setitem(sys.modules, "kernel_shell_tool", SimpleNamespace(publish_host_effects=lambda *a, **k: None))
    codec.configure(run, hashlib.sha256(raw).hexdigest())
    runtime = SimpleNamespace(journal=SimpleNamespace(emit=lambda kind, **fields: events.append(kind)))
    return runtime, events


def _swapped(run: Path) -> dict[str, bytes | None]:
    (run / "parent/pkg.py").write_bytes(b"x")
    (run / "parent/conf/__pycache__").mkdir(parents=True)
    (run / "parent/conf/a.py").write_bytes(b"x")
    (run / "parent/conf/__pycache__/a.cpython-312.pyc").write_bytes(b"cache")
    return {"pkg.py": None, "pkg.py/__init__.py": b"1", "conf/a.py": None, "conf": b"2"}


def test_restore_swaps_files_and_directories_past_a_bytecode_cache(tmp_path, monkeypatch):
    run = stopped_run(tmp_path)
    files = _swapped(run)
    runtime, events = _restoring(monkeypatch, run, files)
    codec.restore(run / "parent", runtime, SimpleNamespace(receipt=lambda *a, **k: None), set(), None)
    assert (run / "parent/pkg.py/__init__.py").read_bytes() == b"1" and (run / "parent/conf").read_bytes() == b"2"
    assert events == ["run_capsule_restored"]


def test_a_stop_between_deletions_and_writes_keeps_the_whole_capsule(tmp_path, monkeypatch):
    run = stopped_run(tmp_path, engine_source=OTHER)
    (run / "parent/old.py").write_bytes(b"x")
    files = {"old.py": None, "new.py": b"x", "app.py": b"VALUE = 2\n"}
    worker = tmp_path / "worker"
    shutil.copytree(run / "parent", worker)
    runtime, events = _restoring(monkeypatch, run, files)
    raw = (run / codec.FILE_NAME).read_bytes()
    spec = json.loads((run / "spec.json").read_text())
    spec["continued_from"] = {"run": "/x/run", "turns_used": 1, "max_turns": 0,
                              "capsule_sha256": hashlib.sha256(raw).hexdigest()}
    (run / "spec.json").write_text(json.dumps(spec))

    def killed(target, data):
        raise KeyboardInterrupt
    monkeypatch.setattr(codec, "_write", killed)
    with pytest.raises(KeyboardInterrupt):
        codec.restore(worker, runtime, None, set(), None)
    assert not (worker / "old.py").exists() and events == []
    capture(run, 0, {})
    assert derive(run).files == files


@pytest.mark.parametrize("typed", ["older", "newest"])
def test_the_remote_allowance_is_judged_on_the_run_that_is_continued(tmp_path, monkeypatch, typed):
    host = {"allow_remote_endpoint": True, "endpoint": "http://127.0.0.1:2222/v1"}
    run, newer = _moved_continuation(tmp_path)
    monkeypatch.setattr(cli.profiles, "host_defaults", lambda name: host)
    monkeypatch.delenv(cli.ALLOW_REMOTE_ENV, raising=False)
    with ExitStack() as scope:
        cli._allow_profile_remote_for_resume(
            SimpleNamespace(run_dir=run if typed == "older" else newer, endpoint=None), scope)
        assert os.environ.get(cli.ALLOW_REMOTE_ENV) == "1"


def test_a_continuation_stopped_before_its_first_request_keeps_the_time_that_was_left(tmp_path):
    configuration = {"values": {"run_timeout_seconds": 600}}
    run = stopped_run(tmp_path, engine_source=OTHER, configuration=configuration,
                      continued_from={"run": "/x/run", "turns_used": 1, "max_turns": 0, "seconds_left": 45.5})
    assert run_continuation.runner.resume_module.configured_run_timeout(run_capsule.read_spec(run)) == 45.5


def test_more_than_a_capsule_can_hold_is_refused_before_a_new_run_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(codec, "MAX_CAPSULE_BYTES", 2 << 20)
    run = stopped_run(tmp_path, engine_source=OTHER)
    capture(run, 1, {"big.txt": b"x" * (2 << 20)})
    with pytest.raises(ResumeRefused, match="TOO_LARGE"):
        derive(run)


def test_a_chat_task_keeps_what_the_session_had_told_the_model(tmp_path):
    session = {"earlier_tasks": [{"task": "add a parser", "result": "applied"}]}
    row = {"msg": "Now test it.", "_bridge_ordinary_brief": f"Now test it.\n\nSESSION FACTS:\n{json.dumps(session)}"}
    context = derive(stopped_run(tmp_path / "a", engine_source=OTHER, public_row=row)).session_context
    assert context.count("SESSION FACTS") == 1
    assert json.loads(context.partition("SESSION FACTS:\n")[2])["chat_session"] == session
    # A continuation of that continuation hands on the chat's facts, not the note about the first stop.
    row = {**row, "_bridge_ordinary_brief": row["msg"] + context}
    again = derive(stopped_run(tmp_path / "b", engine_source=OTHER, public_row=row)).session_context
    assert json.loads(again.partition("SESSION FACTS:\n")[2])["chat_session"] == session


@pytest.mark.parametrize("files, chosen", [
    ({"pkg/a.py": b"x", "pkg/core/__init__.py": b"x"}, "pkg/core/__init__.py"),
    ({"pkg/core/__init__.py": b"x", "lib/engine.py": b"old"}, "lib/engine.py"),
    ({"tests/core.py": b"x", "lib/z.py": b"x"}, "lib/z.py"),
    ({"pkg/notes.md": b"x", "lib/core.py": b"x"}, "lib/core.py"),
    ({"pkg/notes.md": b"x", "lib/a.py": b"x"}, "lib/a.py"),
    ({"lib/a.py": b"x", "pkg/z.py": b"x"}, "pkg/z.py"),
    ({"pkg/b.py": b"x", "pkg/a.py": b"x"}, "pkg/a.py"),
    ({"tests/_witness/core.py": b"old", "node_modules/core.py": b"old", "pkg/core.bin": b"\xff", "z.txt": b"x"}, "z.txt"),
    ({"tests/_witness/core.py": b"old", "pkg/core.bin": b"\xff"}, None),
], ids=["package", "same_bytes", "no_test", "name", "suffix", "folder", "alphabet", "never_host_or_ignored", "none"])
def test_the_file_that_replaces_a_deleted_starting_file(tmp_path, files, chosen):
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    assert codec.closest_file("pkg/core.py", b"old", list(files), tmp_path) == chosen
    assert codec.closest_file("pkg/core.py", b"old", list(files)[::-1], tmp_path) == chosen


@pytest.mark.parametrize("files, chosen", [({"app.py": None, "engine.py": b"x"}, "engine.py"), ({"app.py": None}, "left.py")],
                         ids=["restored_file", "file_that_is_left"])
def test_restore_gives_the_run_a_new_starting_file(tmp_path, monkeypatch, files, chosen):
    run = stopped_run(tmp_path)
    (run / "parent/left.py").write_bytes(b"y")
    worker = tmp_path / "worker"
    shutil.copytree(run / "parent", worker)
    (worker / "a_host_check.py").write_bytes(b"hidden")
    runtime, events = _restoring(monkeypatch, run, files)
    runtime.target, bound = worker / "app.py", []
    runtime.owner, runtime._turtle_baseline_source = SimpleNamespace(fn="run"), "VALUE = 1\n"
    runtime.frame_series = SimpleNamespace(bind_target=lambda path, symbol: bound.append((path, symbol)))

    def publish(runtime, *args, **fields):
        runtime.target = None
    monkeypatch.setitem(sys.modules, "kernel_shell_tool", SimpleNamespace(publish_host_effects=publish))
    target, _ = codec.restore(worker, runtime, SimpleNamespace(receipt=lambda *a, **k: None), set(), None)
    assert target == runtime.target == worker / chosen and "run_capsule_target_replaced" in events
    assert runtime._turtle_baseline_source == ("y" if chosen == "left.py" else "") and bound == [(chosen, "run")]


def test_restore_says_when_no_file_is_left_to_start_from(tmp_path, monkeypatch):
    run = stopped_run(tmp_path)
    files = {path.relative_to(run / "parent").as_posix(): None for path in (run / "parent").rglob("*") if path.is_file()}
    worker = tmp_path / "worker"
    shutil.copytree(run / "parent", worker)
    runtime, _ = _restoring(monkeypatch, run, files)
    runtime.target = worker / "app.py"
    monkeypatch.setitem(sys.modules, "kernel_shell_tool", SimpleNamespace(
        publish_host_effects=lambda runtime, *a, **k: setattr(runtime, "target", None)))
    with pytest.raises(codec.CapsuleError, match="no text file is left"):
        codec.restore(worker, runtime, SimpleNamespace(receipt=lambda *a, **k: None), set(), None)


def test_a_run_that_deleted_every_text_file_is_refused_before_a_new_run_exists(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER)
    capture(run, 1, {"logo.bin": b"\xff"}, deleted=("app.py",))
    assert "[NO_FILE_LEFT]" in refused(run)
    (run / "parent/left.py").write_bytes(b"y")
    assert derive(run).files == {"app.py": None, "logo.bin": b"\xff"}


def test_a_run_that_began_without_files_still_continues(tmp_path):
    run = stopped_run(tmp_path, engine_source=OTHER)
    (run / "parent/app.py").unlink()
    assert derive(run).files == {}


def _edit(name: str | None, result: str = "APPLIED", **fields) -> dict:
    """The receipt of an edit as the engine writes it: only the path that was edited, no list of changed files."""
    target = {} if name is None else {"target_path": name}
    return {"kind": "action_receipt", "receipt": {"kind": "edit", "result_class": result, **target, **fields}}


def _closed(**after: bytes | None) -> dict:
    """The record that closes an action: every file it changed, with the digest of its new content."""
    return {"kind": "action_outcome_closed", "record": {"changes": [
        {"path": name.replace("_", "."), "before": None, "role": "product",
         "after": None if data is None else "sha256:" + hashlib.sha256(data).hexdigest()} for name, data in after.items()]}}


NEW = b"VALUE = 2\n"
RECORDED = {"edit": [_edit("app.py")], "edit_closed": [_edit("app.py"), _closed(app_py=NEW)],
            "batch": [_edit(None, intent="str_replace batch")],
            "batch_closed": [_edit(None, intent="str_replace batch"), _closed(app_py=NEW)],
            "shell": [_receipt("app.py", kind="shell_effect", result_class="APPLIED")],
            "new_file": [_edit("new.py", intent="file_create new.py"), _closed(new_py=b"work\n")]}


@pytest.fixture
def killed(run) -> Path:
    """A run that was killed: no summary.json or final.diff, and workspace/ still holds the starting files."""
    (run / "workspace/app.py").write_bytes((run / "parent/app.py").read_bytes())
    return run


@pytest.mark.parametrize("worker", ["present", "gone", "unclear"])
@pytest.mark.parametrize("how", RECORDED)
def test_a_killed_run_without_its_saved_steps_is_refused(killed, how, worker):
    journal(killed, *RECORDED[how])
    if worker != "gone":
        live = live_tree(killed, {"app.py": b"VALUE = 2\n", "new.py": b"work\n"})
    if worker == "unclear":
        (killed / "worker/continuation-workspaces/b/repo").mkdir(parents=True)
    message = refused(killed)
    assert "[CAPTURE_MISSING]" in message
    assert str(killed / "workspace") not in message, "it holds the starting files, not the work"
    assert (str(live) in message) if worker == "present" else ("continuation-workspaces" not in message)


@pytest.mark.parametrize("rows", [
    [], [_edit("app.py", "REJECTED"), _edit("app.py", "FAILED"), _edit(None, "REJECTED"), _edit("app.py", "NO_OP")],
    [{"kind": "action_receipt", "receipt": {"kind": "state", "intent": "note_update", "result_class": "APPLIED"}}],
    [_receipt("tests/_witness/test_a.py"), _receipt("__pycache__/app.pyc")]],
    ids=["nothing", "refused", "note", "not_product"])
def test_a_run_that_changed_nothing_still_continues_without_saved_steps(killed, rows):
    if rows:
        journal(killed, *rows)
    assert derive(killed).files == {}


@pytest.mark.parametrize("shown_by", ["worker", "journal"])
def test_undone_edits_do_not_refuse_a_run(killed, shown_by):
    rows = [_edit("app.py"), _closed(app_py=NEW), _edit("app.py"), _closed(app_py=b"VALUE = 1\n"),
            _edit("new.py"), _closed(new_py=b"x"), _receipt("new.py", intent="file_delete new.py"), _closed(new_py=None)]
    if shown_by == "worker":
        live_tree(killed, {"app.py": b"VALUE = 1\n"})
        rows = rows[::2]
    journal(killed, *rows)
    assert derive(killed).files == {}


def test_an_undo_that_nothing_shows_is_refused(killed):
    journal(killed, _edit("app.py"), _closed(app_py=NEW), _edit("app.py"))
    assert "[CAPTURE_MISSING]" in refused(killed)


def _call(name: str) -> dict:
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": "{}"}}]}


def _result(request: str, call: int = 0, status: str = "APPLIED", tool: str = "read") -> dict:
    """The row that the engine writes when a call has its result."""
    return {"kind": "native_batch_call_receipt", "origin_request_id": request, "batch_index": call,
            "tool_call_id": f"native_{request}_{call}", "tool": tool, "receipt_status": status}


@pytest.mark.parametrize("worker", [True, False], ids=["worker", "no_worker"])
@pytest.mark.parametrize("log", ["empty", "cut_off", "torn"])
def test_a_journal_that_ends_before_the_edits_does_not_hide_them(killed, log, worker):
    reply(killed, 1, _call("read"))
    reply(killed, 2, _call("str_replace"))
    journal(killed, _result("a"))
    if worker:
        live_tree(killed, {"app.py": b"VALUE = 1\n", "new.py": b"made by an edit that no record names"})
    events = killed / "worker/measurement-runs/a/events.jsonl"
    if log == "empty":
        events.write_text("")
    elif log == "torn":
        write_journal_bytes(events, b'{"kind": "action_rec', append=True)
    message = refused(killed)
    assert "[CAPTURE_MISSING]" in message and "may have changed files" in message
    # Every call is accounted for, and none changed a file.
    journal(killed, _result("a"), _result("b", status="REJECTED"), _edit("app.py", "REJECTED"))
    assert derive(killed).files == {}


@pytest.mark.parametrize("rows, hidden", [
    ([_result("a"), _result("b", tool="str_replace")], False),
    ([_result("a"), _result("a")], True),
    ([_result("a"), _result("b", status="UNKNOWN", tool="str_replace")], True),
    ([_result("a"), _result("b", status="UNKNOWN", tool="str_replace"), _result("b", 1, "NOT_RUN")], True),
    ([_result("a"), _result("b", status="REJECTED", tool="str_replace")], False)],
    ids=["settled", "row_twice", "unknown", "unknown_then_not_run", "refused"])
def test_a_call_counts_as_settled_once_and_only_with_a_known_result(killed, rows, hidden):
    reply(killed, 1, _call("read"))
    reply(killed, 2, _call("str_replace"))
    journal(killed, *rows)
    if hidden:
        assert "[CAPTURE_MISSING]" in refused(killed)
    else:
        assert derive(killed).files == {}


@pytest.mark.parametrize("rows, later", [
    ([_edit("app.py"), _closed(app_py=NEW)], False),
    ([_edit("app.py"), _closed(app_py=NEW), _edit("app.py"), _closed(app_py=b"VALUE = 3\n")], True),
    ([_edit("app.py"), _closed(app_py=NEW), _edit("app.py")], True),
    ([_edit("app.py"), _closed(app_py=NEW), _edit("app.py", "REJECTED"), _closed()], False),
    ([_edit("app.py"), _closed(app_py=NEW), _edit(None), _closed(new_py=b"x")], True),
    ([_edit("app.py"), _closed(app_py=NEW), _edit("new.py"), _closed(new_py=b"x"), _edit("new.py"), _closed(new_py=None)],
     False)], ids=["same", "edited_again", "not_closed", "refused", "other_file", "undone"])
def test_a_newer_change_that_no_step_holds_is_said_when_the_worker_is_gone(run, monkeypatch, rows, later):
    capture(run, 1, {"app.py": NEW})
    journal(run, *rows)
    capsule = derive(run)
    assert capsule.files == {"app.py": NEW} and capsule.unfinished is later
    assert ("last_step_was_interrupted" in capsule.session_context) is later
    lines: list[str] = []
    monkeypatch.setattr(run_continuation.runner, "run", lambda started, printer: {})
    run_continuation.start(capsule, endpoint=None, model=None, timeout_s=None, printer=lines.append)
    assert any("may have made changes after its last saved step" in line for line in lines) is later, lines


@pytest.mark.parametrize("blob", ["whole", "missing"])
def test_a_large_record_is_read_from_its_blob(run, blob):
    from stateframe import best_checkpoint
    with best_checkpoint.workspace_engine_imports():
        from stateframe.engine.kernel_measurement import externalize_journal_fields
    capture(run, 1, {"app.py": NEW})
    row = _closed(app_py=NEW)
    row["record"]["filler"] = "x" * 9000
    journal(run, _edit("app.py"), row)
    events = run / "worker/measurement-runs/a/events.jsonl"
    rows = journal_events(events)
    rows[1] = externalize_journal_fields(rows[1], events)
    assert "$blob" in rows[1]["record"]
    write_journal_bytes(events, "".join(json.dumps(item) + "\n" for item in rows).encode())
    if blob == "missing":
        shutil.rmtree(events.parent / "blobs")
    assert derive(run).unfinished is (blob == "missing"), "a record that cannot be read proves nothing"


def test_a_file_the_model_created_after_the_saved_step_marks_it_as_interrupted(run):
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    live_tree(run, {"app.py": b"VALUE = 2\n", "new.py": b"work\n"})
    journal(run, _edit("app.py"), _edit("new.py", intent="file_create new.py"))
    assert derive(run).unfinished


def test_a_file_that_a_command_deleted_is_named_when_the_worker_is_gone(run):
    (run / "parent/old.py").write_bytes(b"x")
    capture(run, 1, {"app.py": b"VALUE = 2\n"})
    journal(run, _receipt("old.py", kind="shell_effect", effects=[{"path": "old.py", "change": "deleted"}]))
    assert derive(run).kept_deletions == ("old.py",)


def test_a_run_whose_engine_records_are_gone_is_refused_once_it_could_have_changed_files(killed):
    reply(killed, 1, _call("read"))
    assert derive(killed).files == {}
    reply(killed, 2, _call("str_replace"))
    assert "[CAPTURE_MISSING]" in refused(killed)


@pytest.mark.parametrize("damaged", [False, True], ids=["missing", "damaged"])
def test_a_raised_limit_does_not_drop_work_that_only_the_journal_records(killed, damaged):
    journal(killed, _edit("app.py"))
    if damaged:
        capture(killed, 1, {"app.py": b"VALUE = 2\n"}).write_text("{")
    with pytest.raises(ResumeRefused, match="CAPTURE_"):
        run_capsule.saved_step(killed, run_capsule.read_spec(killed))
    # workspace/ with the work in it: the check of that folder refuses and lists the files to copy.
    (killed / "workspace/app.py").write_bytes(b"VALUE = 2\n")
    assert run_capsule.saved_step(killed, run_capsule.read_spec(killed)) == {}


@pytest.mark.parametrize("count, not_carried, listed, more", [
    (0, 0, 0, None), (5, 0, 5, None), (8, 0, 5, 3), (40, 20, 5, 55), (0, 2, 0, 2)])
@pytest.mark.parametrize("incomplete", [False, True])
def test_the_model_is_told_which_checks_failed_and_the_list_is_bounded(
        tmp_path, count, not_carried, listed, more, incomplete):
    checks = [{"requirement": f"Requirement {index}.", "failure": "assert 1 == 2", "still_failing": True}
              for index in range(count)]
    checks.append({"requirement": "Repaired.", "failure": "assert 3 == 4", "still_failing": False})
    text = run_capsule._session_context({}, tmp_path, 2, [], [], False, failed_checks={
        "checks": checks, "not_carried": not_carried, "incomplete": incomplete})
    facts = json.loads(text.partition("SESSION FACTS:\n")[2])
    told = facts.get("generated_checks_that_failed_in_the_earlier_attempt")
    assert "Repaired." not in text and ("earlier_check_results_incomplete" in facts) is incomplete
    assert ("Its check results are not carried over." in facts["earlier_attempt"]) is (more is None and count == 0)
    if told:
        assert len(told["checks"]) == listed and told.get("more_not_listed") == more
        assert told["note"].endswith("Newer results in this request replace them.")
    else:
        assert (count, more) == (0, None)
