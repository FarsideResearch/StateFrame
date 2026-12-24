"""CLI application preserves incomplete status and requires proven, unchanged bytes."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from _journal import delivery_events
from kernel_bridge_evidence import CandidateDelivery

from stateframe import chat, cli, hook_host, runner, shell_host, workcopy

STARTER = "VALUE = 'starter'\n"
SELECTED = "VALUE = 'selected'\n"
CHECKED_FLAGS = ("--apply-changes", "--on-incomplete", "apply-checked")
SAVED_WRITES = "apply_changes = true"
SAVED_POLICY = 'on_incomplete = "apply-checked"'


def _run_args(repo, run_dir):
    return [
        "run",
        "--repo",
        str(repo),
        "--task",
        "Update value.py.",
        "--endpoint",
        "http://127.0.0.1:8080/v1",
        "--model",
        "fixture",
        "--run-dir",
        str(run_dir),
        "--no-project-hooks",
        "--keep-checkpoints",
    ]


@pytest.fixture
def invoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("STATEFRAME_WORKSPACE_OBJECTS", "off")
    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(runner, "_startup_optimization_enabled", lambda: False)
    monkeypatch.setattr(runner, "_check_engine_python", lambda _options: None)
    monkeypatch.setattr(
        runner, "_probe_capabilities", lambda _options: {"display": "fixture"}
    )
    monkeypatch.setattr(runner, "_primary_model_probe", lambda *_args: ({}, None))
    monkeypatch.setattr(runner, "_provider_model", lambda *_args: {})
    monkeypatch.setattr(runner, "check_slot_context", lambda *_args: None)
    monkeypatch.setattr(runner, "_select_prompt_cache_slot", lambda *_args: None)
    monkeypatch.setattr(runner, "_probe_routes", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner, "_select_test_python", lambda *_args: sys.executable)
    monkeypatch.setattr(shell_host, "provision", lambda *_args: None)
    monkeypatch.setattr(
        runner.best_checkpoint, "enabled", lambda *_args, **_kwargs: False
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    app = repo / "value.py"
    app.write_text(STARTER)
    context = repo / "helper.py"
    context.write_text("CONTEXT = True\n")
    run_dir = tmp_path / "run"

    def run(
        result,
        *,
        write_flags=CHECKED_FLAGS,
        sdk_write_options=None,
        retained=True,
        test=True,
        child_exit=0,
        drift=None,
        failed=False,
        changed_test=False,
        json_output=True,
        resume=False,
        final_value=SELECTED,
        after_checks=None,
        pytest_mode=None,
        engine_stop=None,
        later_value=None,
    ):
        def check(command, cwd, **_kwargs):
            # Exercise both baseline and final bytes with a deterministic, offline Python check.
            outcome = subprocess.run(
                shlex.split(command),
                cwd=cwd,
                capture_output=True,
                timeout=5,
                check=False,
            )
            passed = outcome.returncode == 0
            return {
                "command": command,
                "exit_code": 0 if passed else 1,
                "passed": passed,
                "tail": "fixture check",
                "execution_complete": True,
            }

        def drive(run, options, *_args):
            options._engine_stop = engine_stop  # as the watchdog records its stop
            worker = tmp_path / ("resumed-worker" if resume else "fixture-worker")
            worker.mkdir()
            value = worker / "value.py"
            value.write_text(STARTER)
            initial = {"value.py": {}}
            if changed_test:
                (worker / "test_value.py").write_text("def test_value(): assert True\n")
                initial["test_value.py"] = {}
            capture = CandidateDelivery(
                str(run / "worker" / "candidates"),
                {
                    "path": value.name,
                    "files": initial,
                    "parent_src": STARTER,
                },
            )
            capture.capture(worker, 0)
            if resume and result != "SUBMITTED" and final_value == STARTER:
                value.write_text(SELECTED)
                capture.capture(worker, 1)
            value.write_text(final_value)
            if changed_test:
                (worker / "test_value.py").write_text("def test_value(): pass\n")
            if retained:
                capture.remember(worker, ("fixture-public-check",), 1)
            else:
                capture.capture(worker, 1)
            if later_value is not None:  # edited again after the last check
                value.write_text(later_value)
                capture.capture(worker, 2)
            terminal = {"result": result, "steps": 2}
            if result == "SUBMITTED":
                files = {"value.py": final_value.encode()}
                digest = runner._artifact_digest(files)
                sealed = (
                    run / "worker" / "results" / "react_done_submissions" / "fixture"
                )
                sealed.mkdir(parents=True)
                (sealed / f"{digest.removeprefix('sha256:')}.json").write_text(
                    json.dumps(
                        {
                            "schema": "stateframe-done-artifact/2",
                            "artifact_digest": digest,
                            "writes": {"value.py": final_value},
                            "deletes": [],
                        }
                    )
                )
                terminal["submission"] = {
                    "seal_id": "sha256:" + "a" * 64,
                    "artifact_digest": digest,
                    "stored": True,
                }
            (run / "engine-result.json").write_text(json.dumps({"result": terminal}))
            if drift == "unchanged-path":
                context.write_text("CONTEXT = False\n")
            elif drift == "new-file":
                (repo / "added.py").write_text("USER_OWNED = True\n")
            elif drift == "changed-path":
                app.write_text("VALUE = 'user edited'\n")
            return child_exit

        if after_checks:
            prepare = runner.prepare

            def prepare_with_recorded_hooks(*args, **kwargs):
                run, work, spec = prepare(*args, **kwargs)
                spec["hooks"] = {}
                return run, work, spec

            def inspect_hooks(run):
                if after_checks == "hook-containment":
                    raise hook_host.HookRecordsError("fixture hook audit failed")
                (run / "workspace" / "value.py").write_text("VALUE = 'unchecked'\n")
                return {
                    "runs": 0,
                    "denied": 0,
                    "vetoes": 0,
                    "errors": 0,
                    "last_error": None,
                }

            def unexpected_end_hook(*_args, **_kwargs):
                pytest.fail("a resumable stop should not run session-end hooks")

            monkeypatch.setattr(runner, "prepare", prepare_with_recorded_hooks)
            monkeypatch.setattr(hook_host, "hook_record_summary", inspect_hooks)
            monkeypatch.setattr(hook_host, "run_session_end", unexpected_end_hook)
        if not pytest_mode:
            monkeypatch.setattr(runner, "run_test_cmd", check)
        monkeypatch.setattr(runner, "drive", drive)
        argv = _run_args(repo, run_dir)
        if json_output:
            argv += ["--json"]
        argv.extend(write_flags)
        check_command = None
        if pytest_mode:
            # Collection depends on product behavior. The test source is unchanged.
            condition = {
                "lost": "value.VALUE == 'starter'",
                "fixed": "True",
                "quiet": "True",
                "relative": "True",
                "skip": "True",
            }[pytest_mode]
            skip = "value.VALUE == 'selected'" if pytest_mode == "skip" else "False"
            (repo / "test_value.py").write_text(
                "import pytest\nimport value\n"
                "def test_present(): assert value.VALUE\n"
                f"if {condition}:\n"
                f"    @pytest.mark.skipif({skip}, reason='changed behavior')\n"
                "    def test_contract(): assert value.VALUE == 'selected'\n"
            )
            flags = "-qq" if pytest_mode == "quiet" else "-q"
            argv += [
                "--test-cmd",
                f"python -m pytest {flags} test_value.py",
                "--protect-tests",
                "all",
            ]
            if pytest_mode == "relative":
                (repo / "nested").mkdir()
                argv += ["--check", "nested/../test_value.py"]
        elif test:
            allowed = ("starter",) if failed else ("starter", "selected", "completed")
            check_command = shlex.join(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    f"import value; assert value.VALUE in {allowed!r}",
                ]
            )
            argv += ["--check-cmd", check_command]
        if resume:
            argv = ["resume", str(run_dir), "--keep-checkpoints"] + (
                ["--json"] if json_output else []
            )
        if changed_test:
            (repo / "test_value.py").write_text("def test_value(): assert True\n")
            argv += ["--protect-tests", "off"]
        if sdk_write_options is not None:
            assert not resume and check_command is not None
            options = runner.RunOptions(
                repo=repo,
                task="Update value.py.",
                endpoint=runner.Endpoint("http://127.0.0.1:8080/v1", "fixture"),
                run_dir=run_dir,
                keep_checkpoints=True,
                no_project_hooks=True,
                check_cmd=check_command,
                **sdk_write_options,
            )
            direct = runner.run(options, printer=lambda *_: None)
            assert direct == json.loads((run_dir / "summary.json").read_text())
            return direct["exit_code"], direct, capsys.readouterr()
        status = cli.main(argv)
        output = capsys.readouterr()
        summary = json.loads((run_dir / "summary.json").read_text())
        if json_output:
            assert json.loads(output.out) == summary
        return status, summary, output

    return run, repo, run_dir


def _save_editing(tmp_path, *settings):
    path = tmp_path / "user" / ".config" / "stateframe" / "config.toml"
    path.parent.mkdir(parents=True)
    path.touch(mode=0o600, exist_ok=False)
    path.write_text("\n".join(("[editing]", *settings, "")))


def _assert_limit_delivery(status, summary, repo, run_dir, *, applied):
    assert status == summary["exit_code"] == 1
    assert summary["succeeded"] is False
    assert summary["check_outcome"] == "pass"
    assert summary["artifact"] == "partial"
    spec = json.loads((run_dir / "spec.json").read_text())
    if applied:
        assert spec["incomplete_write_policy"] == "apply-checked"
        assert summary["applied_incomplete"] is True
        assert summary["applied_in_place"] == ["value.py"]
    else:
        assert "incomplete_write_policy" not in spec
        assert not summary.get("applied_incomplete")
        assert not summary.get("applied_in_place")
    assert (repo / "value.py").read_text() == (SELECTED if applied else STARTER)
    assert (run_dir / "apply-receipt.json").exists() is applied
    assert not (run_dir / "apply-pending.json").exists()
    assert f"+{SELECTED}" in (run_dir / "final.diff").read_text()


@pytest.mark.parametrize(
    ("settings", "flags", "applied"),
    [
        ((), ("--apply-changes",), True),
        ((), ("--in-place",), True),
        ((SAVED_WRITES,), (), True),
        ((SAVED_WRITES,), ("--on-incomplete", "review"), False),
        (('on_incomplete = "review"',), ("--apply-changes",), False),
        (('on_incomplete = "review"',), CHECKED_FLAGS, True),
        ((), ("--in-place", "--on-incomplete", "review"), False),
        ((SAVED_WRITES, SAVED_POLICY), (), True),
        (('on_incomplete = "auto"',), ("--in-place",), True),
        ((SAVED_WRITES, 'on_incomplete = "review"'), ("--on-incomplete", "auto"), True),
        ((SAVED_WRITES,), ("--on-incomplete", "apply-checked"), True),
        ((SAVED_POLICY,), ("--in-place",), True),
        ((SAVED_WRITES, SAVED_POLICY), ("--on-incomplete", "review"), False),
    ],
)
def test_cli_checked_delivery_follows_write_permission_and_explicit_review(
    invoke, tmp_path, settings, flags, applied
):
    run, repo, run_dir = invoke
    if settings:
        _save_editing(tmp_path, *settings)
    status, summary, _ = run("DEADLINE_EXCEEDED", write_flags=flags)
    assert json.loads((run_dir / "spec.json").read_text())["in_place"] is True
    _assert_limit_delivery(status, summary, repo, run_dir, applied=applied)


@pytest.mark.parametrize("saved", [False, True])
def test_existing_write_permission_still_applies_submission(invoke, tmp_path, saved):
    run, repo, run_dir = invoke
    if saved:
        _save_editing(tmp_path, SAVED_WRITES)
    status, summary, _ = run(
        "SUBMITTED", write_flags=() if saved else ("--apply-changes",)
    )
    assert status == 0 and summary["succeeded"] is True
    assert summary["applied_in_place"] == ["value.py"]
    assert not summary.get("applied_incomplete")
    assert (repo / "value.py").read_text() == SELECTED
    assert (run_dir / "apply-receipt.json").is_file()


@pytest.mark.parametrize(
    ("options", "applied"),
    [
        ({}, False),
        ({"in_place": True}, True),
        ({"in_place": True, "on_incomplete": "review"}, False),
        ({"in_place": True, "on_incomplete": "apply-checked"}, True),
        ({"config_user": True}, True),
        ({"in_place": True, "on_incomplete": "auto"}, True),
        ({"config_user": True, "on_incomplete": "review"}, False),
    ],
)
def test_sdk_incomplete_application_respects_explicit_options(
    invoke, tmp_path, options, applied
):
    run, repo, run_dir = invoke
    _save_editing(tmp_path, SAVED_WRITES, SAVED_POLICY)
    status, summary, _ = run("DEADLINE_EXCEEDED", sdk_write_options=options)
    _assert_limit_delivery(status, summary, repo, run_dir, applied=applied)


@pytest.mark.parametrize("saved", [False, True], ids=["explicit-sdk", "user-config"])
def test_chat_keeps_preview_after_resolving_write_grants(
    invoke, tmp_path, monkeypatch, saved
):
    _, repo, _ = invoke
    if saved:
        _save_editing(tmp_path, SAVED_WRITES, SAVED_POLICY)
    grants = (
        {"config_user": True}
        if saved
        else {"in_place": True, "on_incomplete": "apply-checked"}
    )
    base = runner.RunOptions(
        repo,
        "Base request",
        runner.Endpoint("http://127.0.0.1:8080/v1", "fixture"),
        no_project_hooks=True,
        **grants,
    )
    original = (base.in_place, base.on_incomplete, base._supplied_fields)
    launches = []

    def observe(options, printer):
        launches.append((options.repo, options.in_place, options.on_incomplete))
        return {"engine_result": "STOPPED_INCOMPLETE", "final_diff_error": True}

    # Use the ordinary SDK resolver for both paths, stopping before any provider.
    monkeypatch.setattr(runner, "_start_run", observe)
    runner.run(base)
    session = chat.Session(repo, tmp_path / "chat", base)
    session.start()
    record = session.run_task("Update value.py.")
    assert record.error is None
    assert launches == [(repo, True, "apply-checked"), (session.copy, False, "review")]
    assert session.base is base
    assert (base.in_place, base.on_incomplete, base._supplied_fields) == original
    assert (repo / "value.py").read_text() == STARTER


def _unexpected_provider(*_args, **_kwargs):
    pytest.fail("write policy must be checked before provider access")


@pytest.mark.parametrize(
    ("settings", "project", "flags", "reason"),
    [
        ((), (), ("--on-incomplete", "apply-checked"), "--apply-changes"),
        ((SAVED_POLICY,), (), (), "--apply-changes"),
        ((), (SAVED_POLICY,), ("--apply-changes",), "forbidden in project"),
        (
            (),
            (SAVED_WRITES,),
            ("--on-incomplete", "apply-checked"),
            "forbidden in project",
        ),
    ],
)
def test_cli_rejects_missing_or_project_write_permission_before_start(
    invoke, tmp_path, monkeypatch, capsys, settings, project, flags, reason
):
    _, repo, run_dir = invoke
    if settings:
        _save_editing(tmp_path, *settings)
    if project:
        (repo / "stateframe.toml").write_text("\n".join(("[editing]", *project, "")))
    monkeypatch.setattr(runner, "_probe_capabilities", _unexpected_provider)
    monkeypatch.setattr(runner, "_primary_model_probe", _unexpected_provider)
    status = cli.main([*_run_args(repo, run_dir), "--json", *flags])
    report = json.loads(capsys.readouterr().out)
    assert status == report["exit_code"] == 2
    assert report["succeeded"] is False
    assert reason in report["error"]
    assert not run_dir.exists()
    assert (repo / "value.py").read_text() == STARTER


@pytest.mark.parametrize(
    "options",
    [
        {"on_incomplete": "apply-checked"},
        {"on_incomplete": "apply-checked", "in_place": 1},
        {"on_incomplete": "apply", "in_place": True},
        {"on_incomplete": True, "in_place": True},
    ],
)
def test_sdk_rejects_unrecognized_or_unpaired_policy(invoke, monkeypatch, options):
    _, repo, run_dir = invoke
    monkeypatch.setattr(runner, "_probe_capabilities", _unexpected_provider)
    monkeypatch.setattr(runner, "_primary_model_probe", _unexpected_provider)
    request = runner.RunOptions(
        repo,
        "Update value.py.",
        runner.Endpoint("http://127.0.0.1:8080/v1", "fixture"),
        run_dir=run_dir,
        **options,
    )
    with pytest.raises(runner.RunError, match="--on-incomplete"):
        runner.run(request)
    with pytest.raises(runner.RunError, match="--on-incomplete"):
        runner.prepare(request)
    assert not run_dir.exists()
    assert (repo / "value.py").read_text() == STARTER


@pytest.mark.parametrize(
    ("result", "runtime"),
    [
        ("DEADLINE_EXCEEDED", "budget_stop"),
        ("RESPONSE_BUDGET_EXHAUSTED", "budget_stop"),
        ("USER_LIMIT_REACHED", "budget_stop"),
        ("RUN_INCOMPLETE", "incomplete"),
        ("STOPPED_INCOMPLETE", "incomplete"),
        ("CONTINUATION_BLOCKED", "continuation_blocked"),
    ],
)
def test_cli_applies_checked_capture_and_reports_incomplete(invoke, result, runtime):
    run, repo, run_dir = invoke
    status, summary, output = run(result)
    assert status == summary["exit_code"] == 1
    assert summary["runtime_outcome"] == runtime
    assert summary["engine_result"] == result
    assert summary["succeeded"] is False
    assert summary["artifact"] == "partial"
    assert summary["check_outcome"] == "pass"
    assert summary["applied_incomplete"] is True
    assert summary["applied_in_place"] == ["value.py"]
    assert "in_place_skipped" not in summary
    assert not output.err or "not promoted" not in output.err
    assert (repo / "value.py").read_text() == SELECTED
    assert (run_dir / "workspace" / "value.py").read_text() == SELECTED
    assert f"+{SELECTED}" in (run_dir / "final.diff").read_text()
    receipt = json.loads((run_dir / "apply-receipt.json").read_text())
    (delivery,) = delivery_events(run_dir)
    assert delivery["kind"] == "delivery_receipt"
    assert len(bytes.fromhex(delivery["receipt_id"])) == 16
    assert "selected_files" not in delivery
    spec = json.loads((run_dir / "spec.json").read_text())
    assert spec["incomplete_write_policy"] == "apply-checked"
    assert "apply_checked_incomplete" not in spec
    assert receipt == {
        "applied_files": ["value.py"],
        "disposition": "incomplete",
        "runtime_outcome": runtime,
        "candidate_sha256": summary["tests_after"]["candidate_sha256"],
        "revision": delivery["revision"],
        "delivery_receipt_id": delivery["receipt_id"],
        "check_receipt_id": "fixture-public-check",
        "attempt": 1,
        "run_identity_seed": spec["run_identity_seed"],
    }


STALL_STOP = {"cause": "no_work", "fired_after_s": 100.0, "before_run_deadline_s": 60.0,
              "idle_s": 600.0, "stall_window_s": 600.0}


@pytest.mark.parametrize("result", ["DEADLINE_EXCEEDED", None])
def test_cli_applies_checked_capture_after_a_stalled_engine_stop(invoke, result):
    """The watchdog stopped a stalled engine at its wall (124), with or without a published
    time-limit result: the retained green capture is host-checked and applied like an engine stop."""
    run, repo, run_dir = invoke
    status, summary, _ = run(result, child_exit=124, engine_stop=STALL_STOP)
    assert status == summary["exit_code"] == 1
    assert summary["runtime_outcome"] == "budget_stop"
    assert summary["child_exit_code"] == 124
    assert summary["check_outcome"] == "pass"
    assert summary["applied_incomplete"] is True
    assert summary["applied_in_place"] == ["value.py"]
    assert (repo / "value.py").read_text() == SELECTED
    receipt = json.loads((run_dir / "apply-receipt.json").read_text())
    assert receipt["runtime_outcome"] == "budget_stop"
    assert receipt["check_receipt_id"] == "fixture-public-check"


def test_cli_human_summary_names_applied_bytes_and_incomplete_run(invoke):
    run, _, _ = invoke
    status, _, output = run("DEADLINE_EXCEEDED", json_output=False)
    assert status == 1
    assert "partial diff (applied to repository, run incomplete)" in output.out
    assert "applied to repo (incomplete)" in output.out


@pytest.mark.parametrize(
    ("result", "options", "expected_original"),
    [
        ("DEADLINE_EXCEEDED", {"write_flags": ()}, STARTER),
        # A kill at the run deadline is not checked or applied, as before.
        ("DEADLINE_EXCEEDED", {"child_exit": 124}, STARTER),
        ("DEADLINE_EXCEEDED", {"child_exit": 124, "engine_stop": {"cause": "deadline"}}, STARTER),
        ("DEADLINE_EXCEEDED", {"retained": False}, STARTER),
        ("DEADLINE_EXCEEDED", {"child_exit": 124, "engine_stop": STALL_STOP, "retained": False}, STARTER),
        ("DEADLINE_EXCEEDED", {"child_exit": 124, "engine_stop": STALL_STOP, "failed": True}, STARTER),
        ("ENGINE_ERROR", {"child_exit": 124, "engine_stop": STALL_STOP}, STARTER),
        ("DEADLINE_EXCEEDED", {"test": False}, STARTER),
        ("DEADLINE_EXCEEDED", {"failed": True}, STARTER),
        ("DEADLINE_EXCEEDED", {"changed_test": True}, STARTER),
        ("DEADLINE_EXCEEDED", {"after_checks": "hook-containment"}, STARTER),
        ("DEADLINE_EXCEEDED", {"after_checks": "candidate-drift"}, STARTER),
        ("DEADLINE_EXCEEDED", {"drift": "changed-path"}, "VALUE = 'user edited'\n"),
        ("DEADLINE_EXCEEDED", {"drift": "unchanged-path"}, STARTER),
        ("DEADLINE_EXCEEDED", {"drift": "new-file"}, STARTER),
        ("CANCELLED", {}, STARTER),
        ("ENGINE_ERROR", {"child_exit": 2}, STARTER),
        ("TEST_REPORTED_WRONG", {}, STARTER),
        ("CONTINUATION_BLOCKED", {"retained": False}, STARTER),
        ("CONTINUATION_BLOCKED", {"failed": True}, STARTER),
        ("CONTINUATION_BLOCKED", {"changed_test": True}, STARTER),
        ("CONTINUATION_BLOCKED", {"drift": "changed-path"}, "VALUE = 'user edited'\n"),
        ("CONTINUATION_BLOCKED", {"drift": "unchanged-path"}, STARTER),
        ("CONTINUATION_BLOCKED", {"child_exit": 2}, STARTER),
    ],
)
def test_cli_preserves_preview_or_ineligible_work(
    invoke, result, options, expected_original
):
    run, repo, run_dir = invoke
    _, summary, _ = run(result, **options)
    assert (repo / "value.py").read_text() == expected_original
    assert not summary.get("applied_in_place")
    assert not summary.get("applied_incomplete")
    assert summary["succeeded"] is False
    assert not (run_dir / "apply-receipt.json").exists()
    assert f"+{SELECTED}" in (run_dir / "final.diff").read_text()
    if options.get("write_flags") != ():
        # Every write-enabled ending says why the work stayed in the run directory.
        why = summary.get("apply_error") or summary.get("in_place_skipped")
        assert why, summary
        assert not why.endswith("artifact=partial"), why
    if options.get("drift") == "unchanged-path":
        assert (repo / "helper.py").read_text() == "CONTEXT = False\n"
    if options.get("drift") == "new-file":
        assert (repo / "added.py").read_text() == "USER_OWNED = True\n"


def test_cli_blocked_run_leaves_out_an_edit_made_after_the_last_check(invoke):
    run, repo, run_dir = invoke
    _, summary, _ = run("CONTINUATION_BLOCKED", later_value="VALUE = 'completed'\n")
    assert (repo / "value.py").read_text() == SELECTED
    assert (run_dir / "workspace" / "value.py").read_text() == SELECTED
    assert summary["applied_incomplete"] is True
    assert "completed" not in (run_dir / "final.diff").read_text()


@pytest.mark.parametrize("result", ["DEADLINE_EXCEEDED", "SUBMITTED"])
def test_cli_resume_can_apply_checked_return_to_start(invoke, result):
    run, repo, run_dir = invoke
    first_status, _, _ = run("DEADLINE_EXCEEDED")
    assert first_status == 1
    assert (repo / "value.py").read_text() == SELECTED

    status, summary, _ = run(result, resume=True, final_value=STARTER)
    assert status == (0 if result == "SUBMITTED" else 1)
    assert (
        summary["files_changed"] == []
    )  # The attempt's patch is still relative to the immutable start.
    assert summary["applied_in_place"] == ["value.py"]
    assert (repo / "value.py").read_text() == STARTER
    assert (run_dir / "parent" / "value.py").read_text() == STARTER
    assert (
        run_dir / "attempts" / "1" / "workspace" / "value.py"
    ).read_text() == SELECTED
    assert json.loads((run_dir / "attempts" / "1" / "summary.json").read_text())[
        "applied_incomplete"
    ]


@pytest.mark.parametrize(
    "tamper", ["identity", "candidate", "missing-receipt", "user", "restore-start-user"]
)
def test_cli_resume_preserves_original_when_previous_application_cannot_be_verified(
    invoke, tamper
):
    run, repo, run_dir = invoke
    first_status, _, _ = run("DEADLINE_EXCEEDED")
    assert first_status == 1
    receipt_path = run_dir / "apply-receipt.json"
    original = SELECTED
    if tamper == "identity":
        receipt = json.loads(receipt_path.read_text())
        receipt["run_identity_seed"] = "another-run"
        receipt_path.write_text(json.dumps(receipt))
    elif tamper == "candidate":
        (run_dir / "workspace" / "helper.py").write_text("CONTEXT = False\n")
    elif tamper == "missing-receipt":
        receipt_path.rename(run_dir / "fixture-held-receipt.json")
    else:
        original = (
            STARTER if tamper == "restore-start-user" else "VALUE = 'user edit'\n"
        )
        (repo / "value.py").write_text(original)
    prior_receipt = receipt_path.read_bytes() if receipt_path.exists() else None

    status, summary, _ = run(
        "SUBMITTED", resume=True, final_value="VALUE = 'completed'\n"
    )
    assert status == 2
    assert summary["succeeded"] is False
    assert summary["apply_error"]
    assert (repo / "value.py").read_text() == original
    if prior_receipt is None:
        assert not receipt_path.exists()
    else:
        assert receipt_path.read_bytes() == prior_receipt


def test_strict_apply_checks_complete_context_before_first_replacement(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(STARTER)
    (repo / "z.py").write_text(STARTER)
    (repo / "untouched.py").write_text(STARTER)
    work = workcopy.create(repo, tmp_path / "candidate")
    (work.copy / "a.py").write_text(SELECTED)
    (work.copy / "z.py").unlink()
    (work.copy / "added.py").write_text(SELECTED)
    verified = {}
    runner.candidate_digest(work.copy, file_digests=verified)
    monkeypatch.setenv("STATEFRAME_COLLAB_DRIFT", "on")
    real_open = os.open
    drifted = False

    def open_and_edit_context(path, flags, *args, **kwargs):
        nonlocal drifted
        descriptor = real_open(path, flags, *args, **kwargs)
        if (
            not drifted
            and flags & os.O_CREAT
            and Path(path).name.startswith(".stateframe-")
        ):
            drifted = True
            (repo / "untouched.py").write_text("VALUE = 'user edit'\n")
        return descriptor

    monkeypatch.setattr(workcopy.os, "open", open_and_edit_context)
    with pytest.raises(
        workcopy.WorkCopyError,
        match="original context changed since the start: untouched.py",
    ):
        runner._apply_checked_context(work, workcopy.changed_files(work), verified)
    assert drifted
    assert (repo / "a.py").read_text() == STARTER
    assert (repo / "z.py").read_text() == STARTER
    assert not (repo / "added.py").exists()
    assert (repo / "untouched.py").read_text() == "VALUE = 'user edit'\n"
    assert not list(repo.glob(".stateframe-*.tmp"))


def test_strict_apply_exports_exact_including_creation_and_deletion(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "removed.py").write_text(STARTER)
    work = workcopy.create(repo, tmp_path / "candidate")
    (work.copy / "removed.py").unlink()
    (work.copy / "new").mkdir()
    (work.copy / "new" / "added.py").write_text(SELECTED)
    checked_files = {}
    expected = runner.candidate_digest(work.copy, file_digests=checked_files)
    assert runner._apply_checked_context(
        work, workcopy.changed_files(work), checked_files
    ) == ["new/added.py", "removed.py"]
    assert runner.candidate_digest(repo) == expected
    assert not list(repo.rglob(".stateframe-*.tmp"))


def test_strict_apply_refuses_staged_bytes_changed_in_place(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(STARTER)
    (repo / "b.py").write_text(STARTER)
    work = workcopy.create(repo, tmp_path / "candidate")
    (work.copy / "a.py").write_text(SELECTED)
    (work.copy / "b.py").write_text(SELECTED)
    checked_files = {}
    runner.candidate_digest(work.copy, file_digests=checked_files)
    require_context = workcopy._require_start_context

    def tamper_after_context_check(original, baseline, staged=None):
        require_context(original, baseline, staged)
        if staged:
            _, temporary, _ = staged["b.py"]
            (original / temporary).write_text("VALUE = 'not checked'\n")

    monkeypatch.setattr(workcopy, "_require_start_context", tamper_after_context_check)
    with pytest.raises(
        workcopy.WorkCopyError, match="staged bytes changed after verification"
    ):
        runner._apply_checked_context(work, workcopy.changed_files(work), checked_files)
    assert (repo / "a.py").read_text() == STARTER
    assert (repo / "b.py").read_text() == STARTER
    assert not list(repo.glob(".stateframe-*.tmp"))


def test_cli_resume_recognizes_existing_checked_delivery_without_rewriting(invoke):
    run, repo, run_dir = invoke
    status, _, _ = run("DEADLINE_EXCEEDED")
    assert status == 1
    prior = (run_dir / "apply-receipt.json").read_bytes()
    info = (repo / "value.py").stat()

    status, summary, output = run("DEADLINE_EXCEEDED", resume=True, json_output=False)
    assert status == 1
    assert summary["already_applied_in_place"] is True
    assert summary["applied_in_place"] == []
    assert not summary.get("applied_incomplete")
    assert "partial diff (checked bytes already applied)" in output.out
    assert (repo / "value.py").stat().st_mtime_ns == info.st_mtime_ns
    assert (repo / "value.py").stat().st_ino == info.st_ino
    assert (run_dir / "apply-receipt.json").read_bytes() == prior


@pytest.mark.parametrize(
    ("kind", "ledger", "allowed"),
    [
        ("pytest", None, False),
        ("pytest", {"state": "unknown"}, False),
        ("pytest", {"state": "regressed"}, False),
        ("pytest", {"state": "ok"}, False),
        ("pytest", {"state": "ok", "missing": ["test_a"]}, False),
        ("pytest", {"state": "ok", "failed": ["test_a"]}, False),
        ("pytest", {"state": "ok", "missing": [], "failed": []}, True),
        ("generic", None, True),
        ("generic", {"state": "unknown", "missing": [], "failed": []}, True),
        ("generic", {"state": "unknown", "missing": ["test_a"]}, False),
        ("generic", {"state": "ok", "failed": ["test_a"]}, False),
    ],
)
def test_incomplete_apply_requires_the_required_test_evidence_available_for_runner(
    kind, ledger, allowed
):
    digest = "1" * 64
    summary = {
        "engine_terminal": {"result": "DEADLINE_EXCEEDED"},
        "runtime_outcome": "budget_stop",
        "child_exit_code": 0,
        "artifact": "partial",
        "candidate_captured": True,
        "check_outcome": "pass",
        "candidate_sha256": digest,
        "tests_after": {"exit_code": 0, "passed": True, "candidate_sha256": digest},
        "test_execution_evidence": kind == "pytest",
        "runner_kind": kind,
    }
    if ledger is not None:
        summary["required_test_ledger"] = ledger
    reason = runner._incomplete_apply_refusal(
        summary,
        selection_reason="last_green",
        check_receipt_id="fixture-check",
        selection_bound=True,
        declared_check=kind == "generic",
    )
    assert (reason is None) is allowed
    if not allowed:
        assert reason == "required test evidence is missing or regressed"


def test_strict_apply_refuses_projection_that_would_drop_protected_witness_scratch(
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(STARTER)
    scratch = repo / ".test-tmp" / "user-data.txt"
    scratch.parent.mkdir()
    scratch.write_text("existing local data\n")
    work = workcopy.create(repo, tmp_path / "candidate")
    (work.copy / "a.py").write_text(SELECTED)
    (work.copy / ".test-tmp" / "user-data.txt").rename(tmp_path / "retained-fixture")
    checked_files = {}
    runner.candidate_digest(work.copy, file_digests=checked_files)
    changes = runner._promotion_changes_for_summary(
        work.baseline, checked_files, schedule_witness_enabled=True
    )

    with pytest.raises(
        workcopy.WorkCopyError,
        match="source application would differ from the checked candidate",
    ):
        runner._apply_checked_context(work, changes, checked_files)
    assert scratch.read_text() == "existing local data\n"
    assert (repo / "a.py").read_text() == STARTER


@pytest.mark.parametrize("mode", ["fixed", "lost", "skip", "quiet", "relative"])
def test_review_real_pytest_requires_original_failing_case(invoke, mode):
    run, repo, run_dir = invoke
    status, summary, _ = run("DEADLINE_EXCEEDED", pytest_mode=mode, write_flags=("--apply-changes",))
    assert status == 1
    assert summary["tests_before"]["passed"] is False
    assert summary["tests_after"]["passed"] is True
    assert summary["required_test_ledger"]["state"] == "ok"
    assert summary["protect_tests"] == "all"
    if mode in {"fixed", "quiet", "relative"}:
        assert summary.get("applied_incomplete") is True, summary.get(
            "in_place_skipped"
        )
        assert (repo / "value.py").read_text() == SELECTED
        assert (run_dir / "apply-receipt.json").is_file()
    else:
        assert "pytest selection" in summary["in_place_skipped"]
        assert (repo / "value.py").read_text() == STARTER
        assert not (run_dir / "apply-receipt.json").exists()
    assert not (run_dir / "apply-pending.json").exists()


@pytest.mark.parametrize("result", ["SUBMITTED", "DEADLINE_EXCEEDED"])
@pytest.mark.parametrize("old_private_grant", [False, True])
def test_review_legacy_resume_keeps_success_only_permission(
    invoke, result, old_private_grant
):
    run, repo, run_dir = invoke
    _, summary, _ = run("DEADLINE_EXCEEDED", retained=False)
    assert not summary.get("applied_in_place")
    spec_path = run_dir / "spec.json"
    spec = json.loads(spec_path.read_text())
    assert spec.pop("incomplete_write_policy") == "apply-checked"
    if old_private_grant:
        spec["apply_checked_incomplete"] = True
    spec_path.write_text(json.dumps(spec))
    status, summary, _ = run(result, resume=True)
    completed = result == "SUBMITTED"
    assert status == (0 if completed else 1)
    assert (repo / "value.py").read_text() == (SELECTED if completed else STARTER)
    assert not summary.get("applied_incomplete")


@pytest.mark.parametrize("granted", [False, True])
def test_resume_uses_recorded_grant_despite_new_user_settings(
    invoke, tmp_path, granted
):
    run, repo, run_dir = invoke
    status, _, _ = run(
        "DEADLINE_EXCEEDED",
        retained=False,
        write_flags=("--apply-changes",) if granted else ("--in-place", "--on-incomplete", "review"),
    )
    assert status == 1 and (repo / "value.py").read_text() == STARTER
    _save_editing(
        tmp_path, SAVED_WRITES, 'on_incomplete = "review"' if granted else SAVED_POLICY
    )
    status, summary, _ = run("DEADLINE_EXCEEDED", resume=True)
    _assert_limit_delivery(status, summary, repo, run_dir, applied=granted)


@pytest.mark.parametrize("sdk_options", [None, {"config_user": True, "in_place": False}])
def test_auto_does_not_grant_writes(invoke, tmp_path, sdk_options):
    run, repo, run_dir = invoke
    if sdk_options is not None:
        _save_editing(tmp_path, SAVED_WRITES)
    status, summary, _ = run(
        "DEADLINE_EXCEEDED", write_flags=("--on-incomplete", "auto"), sdk_write_options=sdk_options
    )
    assert json.loads((run_dir / "spec.json").read_text())["in_place"] is False
    _assert_limit_delivery(status, summary, repo, run_dir, applied=False)


def test_explicit_pytest_files_must_run_even_when_the_command_is_green():
    observed = {
        "required_test_report": {
            "complete": True,
            "outcomes": {"test_a.py::test_a": "passed", "test_b.py::test_b": "skipped"},
        }
    }
    check = runner._pytest_inventory_preserved
    assert check(observed, observed, ["./test_a.py"])
    assert not check(observed, observed, ["test_a.py", "test_b.py"])
    assert not check(observed, observed, ["test_missing.py"])
    assert not check(observed, {}, [])
    assert not check({}, observed, [])


def test_review_unconfirmed_write_blocks_later_resume(invoke, monkeypatch):
    run, repo, run_dir = invoke
    pending = run_dir / "apply-pending.json"

    def interrupt(work, changes, checked_files):
        assert json.loads(pending.read_text())["candidate_sha256"]
        (work.original / "value.py").write_text(SELECTED)
        raise workcopy.WorkCopyError("simulated interruption after replacement")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_apply_checked_context", interrupt)
        _, summary, _ = run("DEADLINE_EXCEEDED")
    assert summary["apply_error"] and pending.exists()
    assert not (run_dir / "apply-receipt.json").exists()
    status, summary, _ = run("SUBMITTED", resume=True, final_value=STARTER)
    assert status == 2 and not summary["succeeded"]
    assert "did not finish safely" in summary["apply_error"]
    assert (repo / "value.py").read_text() == SELECTED
    assert pending.exists()


@pytest.mark.host_sandbox
def test_incomplete_delivery_uses_real_checked_files_at_turn_limit(tmp_path):
    """A later bad edit cannot strand a verified working change on a capped run."""
    from engine_run import run_monitored
    from test_best_checkpoint import _e2e_profile

    from stateframe.scripted_endpoint import Script, serve

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("from .value import VALUE\n")
    product = repo / "pkg/value.py"
    product.write_text("VALUE = 1\n")
    check = repo / "tests/test_value.py"
    original = "from pkg.value import VALUE\ndef test_value():\n    assert VALUE == 3\n"
    check.write_text(original)

    def step(tool, **arguments):
        return {"tool": tool, "required": True, "arguments": arguments}

    script = Script(
        {
            "model": "scripted",
            "tokenize": {"mode": "ok"},
            "steps": [
                step(
                    "str_replace",
                    path="pkg/value.py",
                    old_str="VALUE = 1",
                    new_str="VALUE = 3",
                ),
                step("run_tests", target="tests/test_value.py"),
                step(
                    "str_replace",
                    path="pkg/value.py",
                    old_str="VALUE = 3",
                    new_str="VALUE = 4",
                ),
            ],
        }
    )
    run = tmp_path / "run"
    server = serve(script)
    try:
        result = run_monitored(
            [
                sys.executable,
                "-m",
                "stateframe",
                "run",
                "--repo",
                str(repo),
                "--task",
                "Set VALUE to three in pkg/value.py. Keep the package importable.",
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--model",
                "scripted",
                "--run-dir",
                str(run),
                "--test-python",
                sys.executable,
                "--max-turns",
                "3",
                "--protect-tests",
                "all",
                "--apply-changes",
                "--profile",
                str(_e2e_profile(tmp_path)),
                "--json",
            ],
            env={
                **os.environ,
                "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            },
            expected_seconds=240,
        )
    finally:
        server.shutdown()
        server.server_close()
    script.assert_consumed()
    summary = json.loads((run / "summary.json").read_text())
    assert result.returncode == summary["exit_code"] == 1
    assert summary["runtime_outcome"] == "budget_stop"
    assert summary["succeeded"] is False
    assert summary.get("applied_incomplete") is True, summary.get("in_place_skipped")
    assert summary["applied_in_place"] == ["pkg/value.py"]
    assert check.read_text() == original
    assert product.read_text() == "VALUE = 3\n"
    receipt = json.loads((run / "apply-receipt.json").read_text())
    assert receipt["candidate_sha256"] == summary["tests_after"]["candidate_sha256"]
    assert runner.candidate_digest(repo) == runner.candidate_digest(run / "workspace")
    assert runner.candidate_digest(repo) == receipt["candidate_sha256"]
