"""Finish eligibility and run environment retention follow resume's terminal policy."""
from __future__ import annotations

import json
import hashlib
import sys
from types import SimpleNamespace

import pytest

from _journal import journal_bytes
from _storage_journal import locked_journal_writer
from stateframe import resume, runner, storage_gc


@pytest.mark.parametrize(("result", "finished"), [
    ("SUBMITTED", True),
    ("HARNESS_CONTRACT", True),
    ("FINALIZATION_ERROR", True),
    ("STOPPED_INCOMPLETE", False),
    ("CANCELLED", False),
    ("KILLED", False),
    ("CRASHED", False),
    ("RESPONSE_BUDGET_EXHAUSTED", False),
    ("INTERRUPTED", False),
])
def test_run_finished_for_good_requires_a_nonresumable_terminal_result(tmp_path, result, finished):
    run = tmp_path / result
    run.mkdir()
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": result}}))

    assert resume.run_finished_for_good(run) is finished


@pytest.mark.parametrize("with_summary", [True, False])
@pytest.mark.parametrize(("result", "cause", "finished"), [
    ("HARNESS_CONTRACT", "workspace_changed", False),
    ("HARNESS_CONTRACT", "something_else", True),
    ("SUBMITTED", "workspace_changed", True),
])
def test_a_stop_after_an_outside_file_change_keeps_its_checkpoints(
        tmp_path, result, cause, finished, with_summary):
    terminal = {"result": result, "stop_cause": cause}
    (tmp_path / "engine-result.json").write_text(json.dumps({"result": terminal}))
    if with_summary:
        (tmp_path / "summary.json").write_text(json.dumps({"engine_terminal": terminal}))
    saved = tmp_path / "checkpoints/one"
    saved.mkdir(parents=True)
    (saved / "state").write_text("state")

    assert resume.run_finished_for_good(tmp_path) is finished
    runner.clean_finished_checkpoints(tmp_path)
    assert saved.exists() is not finished


def test_finished_run_env_manifest_is_written_before_env_is_removed(tmp_path):
    run = tmp_path / "run"
    site = run / "env/lib/python3.11/site-packages/demo_pkg-1.2.dist-info"
    site.mkdir(parents=True)
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": "SUBMITTED"}}))
    (run / "env-sites.json").write_text('["/kept/site-packages"]')
    (run / "env/pyvenv.cfg").write_text(
        "home = /usr/bin\nimplementation = CPython\nversion_info = 3.11.8\n")
    (site / "METADATA").write_text("Name: Demo_Pkg\nVersion: 1.2\n\n")
    (site / "RECORD").write_bytes(b"demo_pkg/__init__.py,,\n")
    (site / "direct_url.json").write_text(json.dumps({
        "url": "file:///workspace/demo_pkg", "dir_info": {"editable": True}}))
    (site.parent / "demo_pkg").mkdir()
    (site.parent / "demo_pkg/__init__.py").write_text("VALUE = 1\n")

    removed = runner.clean_finished_run_env(run)

    manifest = json.loads((run / "env-manifest.json").read_text())
    assert removed > 0
    assert not (run / "env").exists()
    assert (run / "env-sites.json").read_text() == '["/kept/site-packages"]'
    assert manifest["python_version"] == "3.11.8"
    assert manifest["python_implementation"] == "CPython"
    assert manifest["platform"] == sys.platform and manifest["machine"]
    assert manifest["interpreter_path"] == str(run / "env/bin/python")
    assert manifest["distributions"] == [{
        "name": "demo-pkg", "version": "1.2",
        "record_sha256": hashlib.sha256(b"demo_pkg/__init__.py,,\n").hexdigest(),
        "record_payload_sha256": hashlib.sha256(b"").hexdigest(),
        "direct_url": {"url": "file:///workspace/demo_pkg", "dir_info": {"editable": True}},
        "editable": True,
    }]
    assert manifest["file_count"] >= 3
    assert manifest["byte_count"] > 0


def test_env_manifest_redacts_direct_url_credentials(tmp_path):
    run = tmp_path / "run"
    site = run / "env/lib/python3.11/site-packages/private_pkg-1.0.dist-info"
    site.mkdir(parents=True)
    (run / "env/pyvenv.cfg").write_text("implementation = CPython\nversion_info = 3.11.8\n")
    (site / "METADATA").write_text("Name: private-pkg\nVersion: 1.0\n\n")
    (site / "RECORD").write_bytes(b"private_pkg/__init__.py,,\n")
    (site / "direct_url.json").write_text(json.dumps({
        "url": "https://user:password@example.test/pkg?access_token=secret&"
               "X-Amz-Signature=signed-secret&ref=main#access_token=fragment-secret",
        "vcs_info": {"commit_id": "abc123"},
    }))

    from stateframe.storage_gc import build_env_manifest
    manifest = build_env_manifest(run)

    url = manifest["distributions"][0]["direct_url"]["url"]
    assert "user" not in url and "password" not in url and "secret" not in url
    assert "redacted" in url.lower() and "ref=main" in url

    from stateframe.storage_gc import _safe_direct_url
    malformed = _safe_direct_url("https://user:secret@example.test/pkg")
    assert malformed == {"_unparsed": True}


def test_env_manifest_uses_run_interpreter_when_venv_config_omits_implementation(tmp_path, monkeypatch):
    run = tmp_path / "run"
    env = run / "env"
    env.mkdir(parents=True)
    (env / "pyvenv.cfg").write_text(f"version = {'.'.join(map(str, sys.version_info[:3]))}\n")
    (run / "spec.json").write_text(json.dumps({"run_env_source_python": sys.executable}))
    monkeypatch.setattr(storage_gc, "sys", SimpleNamespace(
        implementation=SimpleNamespace(name="wrong-interpreter"), version_info=(9, 9, 9),
        platform=sys.platform))

    manifest = storage_gc.build_env_manifest(run)

    assert manifest["python_implementation"] == sys.implementation.name


def test_keep_run_env_switch_and_flag_preserve_environment(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "env").mkdir(parents=True)
    (run / "env/file").write_text("retain")
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": "SUBMITTED"}}))

    assert runner.clean_finished_run_env(run, keep=True) is None
    assert (run / "env/file").read_text() == "retain"

    monkeypatch.setenv("STATEFRAME_KEEP_RUN_ENV", "on")
    assert runner.clean_finished_run_env(run) is None
    assert (run / "env/file").read_text() == "retain"


def test_env_switches_are_host_settings_and_cli_exposes_retention(tmp_path, monkeypatch):
    from stateframe.cli import build_parser

    assert runner.OPT_IN_SWITCHES["STATEFRAME_KEEP_RUN_ENV"] == ("on", "off")
    assert runner.OPT_IN_SWITCHES["STATEFRAME_ENV_SEED"] == ("auto", "copy")
    assert {"STATEFRAME_KEEP_RUN_ENV", "STATEFRAME_ENV_SEED"} <= runner.SHELL_SETTINGS
    monkeypatch.setenv("STATEFRAME_KEEP_RUN_ENV", "on")
    monkeypatch.setenv("STATEFRAME_ENV_SEED", "copy")
    assert not ({"STATEFRAME_KEEP_RUN_ENV", "STATEFRAME_ENV_SEED"} & set(runner.resolve_opt_in_switches()))
    run_args = build_parser().parse_args([
        "run", "--repo", str(tmp_path), "--task", "task", "--profile", "r2hc3", "--endpoint", "http://localhost:8080/v1",
        "--model", "local", "--keep-run-env"])
    assert run_args.keep_run_env is True
    resume_args = build_parser().parse_args(["resume", str(tmp_path), "--keep-run-env"])
    assert resume_args.keep_run_env is True


def test_finish_run_storage_calls_all_sealers_and_cleanup_is_best_effort(tmp_path, monkeypatch, capsys):
    from stateframe import storage_gc

    calls = []
    monkeypatch.setattr(resume, "run_finished_for_good", lambda _run: True)
    monkeypatch.setattr(runner, "clean_finished_checkpoints",
                        lambda *_args, **_kwargs: calls.append("checkpoints") or 11)
    monkeypatch.setattr(runner, "clean_finished_run_env",
                        lambda *_args, **_kwargs: calls.append("env") or 22)
    monkeypatch.setattr(storage_gc, "seal_measurements",
                        lambda *_args, **_kwargs: calls.append("measurements"))
    monkeypatch.setattr(storage_gc, "seal_requests",
                        lambda *_args, **_kwargs: calls.append("requests"))

    result = runner.finish_run_storage(tmp_path)

    assert result == {"checkpoints": 11, "env": 22}
    assert calls == ["checkpoints", "env", "measurements", "requests"]

    def fail(*_args, **_kwargs):
        raise OSError("injected storage failure")

    monkeypatch.setattr(runner, "clean_finished_checkpoints", fail)
    monkeypatch.setattr(runner, "clean_finished_run_env", fail)
    monkeypatch.setattr(storage_gc, "seal_measurements", fail)
    monkeypatch.setattr(storage_gc, "seal_requests", fail)
    result = runner.finish_run_storage(tmp_path)

    assert result == {"checkpoints": None, "env": None}
    assert capsys.readouterr().out.count("warning:") >= 4


def test_finish_run_storage_passes_startup_identity_to_request_sealer(tmp_path, monkeypatch):
    from stateframe import storage_gc

    identity = {
        "realpath": str(tmp_path / "stateframe-home"),
        "home_st_dev": 1,
        "home_st_ino": 2,
        "key_st_dev": 3,
        "key_st_ino": 4,
    }
    received = {}
    monkeypatch.setattr(resume, "run_finished_for_good", lambda _run: True)
    monkeypatch.setattr(runner, "clean_finished_checkpoints", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(runner, "clean_finished_run_env", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(storage_gc, "seal_measurements", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(storage_gc, "seal_requests", lambda *_args, **kwargs: received.update(kwargs))

    runner.finish_run_storage(tmp_path, startup_home_identity=identity)

    assert received["startup_home_identity"] == identity


def test_checkpoint_cleanup_failure_is_reported_and_does_not_change_result(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/0001/state.pkl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": "SUBMITTED"}}))

    def fail(*_args, ignore_errors=False, **_kwargs):
        if ignore_errors:
            return None
        raise PermissionError("injected removal failure")

    monkeypatch.setattr(storage_gc.shutil, "rmtree", fail)
    result = runner.finish_run_storage(run)

    assert result["checkpoints"] is None
    assert checkpoint.is_file()
    assert "checkpoints were not removed" in capsys.readouterr().out


def _stopped_run(run):
    """A budget-stopped run with a checkpoint, an environment and loose measurement records."""
    import hashlib
    import zlib

    journal = run / "worker/measurement-runs/abc"
    (journal / "blobs").mkdir(parents=True)
    payload = b'{"text":"evidence"}'
    digest = hashlib.sha256(payload).hexdigest()
    (journal / "blobs" / f"{digest}.zlib").write_bytes(zlib.compress(payload))
    (journal / "events.jsonl").write_text('{"kind":"run_started"}\n')
    for name in ("checkpoints/0001/state.pkl", "env/pyvenv.cfg", "worker/candidates/1.json",
                 "worker/continuation-workspaces/w/repo/app.py", "parent/app.py", "workspace/app.py",
                 "tool-tape.jsonl", "sends.jsonl"):
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("kept")
    (run / "engine-result.json").write_text(json.dumps({"result": {"result": "RESPONSE_BUDGET_EXHAUSTED"}}))
    return journal, digest


def test_a_resumable_stop_seals_records_and_keeps_all_resume_state(tmp_path):
    from stateframe.engine.kernel_journal_store import open_journal
    from stateframe.engine.kernel_measurement import _read_journal_blob

    journal, digest = _stopped_run(tmp_path)
    kept = {path: path.read_bytes() for path in tmp_path.rglob("*")
            if path.is_file() and journal not in path.parents}

    assert runner.finish_run_storage(tmp_path) == {"checkpoints": None, "env": None}

    assert {path: path.read_bytes() for path in kept} == kept
    assert not (journal / "events.jsonl").exists()
    assert not list((journal / "blobs").glob("*.zlib"))
    with open_journal(journal) as source:
        assert source.read() == '{"kind":"run_started"}\n'
    assert _read_journal_blob(journal / "events.jsonl", digest) == b'{"text":"evidence"}'


@pytest.mark.parametrize("intent", [".journal-publication", ".journal-observer-report"])
def test_a_journal_with_an_interrupted_append_stays_loose_for_resume(tmp_path, intent):
    # resume.archive_attempt repairs these against the plain events.jsonl.
    journal, digest = _stopped_run(tmp_path)
    (journal / intent).write_text("{}")

    runner.finish_run_storage(tmp_path)

    assert (journal / "events.jsonl").is_file()
    assert (journal / "blobs" / f"{digest}.zlib").is_file()


def test_a_journal_that_is_still_being_written_is_not_sealed(tmp_path, capsys):
    journal, digest = _stopped_run(tmp_path)
    with locked_journal_writer(journal / "events.jsonl") as writer:
        runner.finish_run_storage(tmp_path)
        assert "journal writer still holds" in capsys.readouterr().out
        writer.write(b'{"kind":"late"}\n')
    assert journal_bytes(journal).endswith(b'{"kind":"late"}\n')
    assert (journal / "blobs" / f"{digest}.zlib").is_file()
    runner.finish_run_storage(tmp_path)
    assert (journal / "events.jsonl.xz").is_file()


def test_compacted_records_are_private_to_the_owner(tmp_path):
    journal, _digest = _stopped_run(tmp_path)
    (tmp_path / "requests").mkdir()
    (tmp_path / "requests/0001.json").write_text('{"n":1}')
    runner.finish_run_storage(tmp_path)
    for path in (journal / "events.jsonl.xz", tmp_path / "requests.pack.xz"):
        assert path.stat().st_mode & 0o777 == 0o600


def test_a_finished_run_seals_a_journal_that_resume_will_never_repair(tmp_path, monkeypatch):
    journal, _digest = _stopped_run(tmp_path)
    (journal / ".journal-publication").write_text("{}")
    monkeypatch.setattr(resume, "run_finished_for_good", lambda _run: True)
    runner.finish_run_storage(tmp_path)
    assert (journal / "events.jsonl.xz").is_file()


def _slow_storage(monkeypatch, *, interrupt=None):
    """Make journal sealing hang the way a large journal does, inside the step's own error handling."""
    import time

    from stateframe.engine import kernel_journal_store

    def slow(plain, temporary):
        temporary.write_bytes(b"partial")
        if interrupt is not None:
            raise interrupt
        while True:
            time.sleep(0.01)

    monkeypatch.setattr(kernel_journal_store, "_write_sealed_journal", slow)
    from stateframe import storage_gc
    monkeypatch.setattr(storage_gc, "_measurement_api", lambda: kernel_journal_store)


def _options(tmp_path, seconds):
    import time
    from types import SimpleNamespace

    return SimpleNamespace(timeout_s=seconds, _deadline=None if seconds is None else time.monotonic() + seconds,
                           keep_checkpoints=False, keep_run_env=False,
                           _stateframe_home_identity=runner._STARTUP_HOME_IDENTITY_UNSET)


def test_slow_storage_work_never_turns_a_stop_at_the_time_limit_into_an_error(tmp_path, monkeypatch):
    import signal
    import time

    journal, digest = _stopped_run(tmp_path)
    _slow_storage(monkeypatch)
    options, lines = _options(tmp_path, 8.0), []  # storage work is stopped 3 s before the limit

    with runner._wall_deadline(options):  # raises RunDeadlineExceeded while the limit is enforced
        deadline = runner._end_run_limit(options)
        assert runner._finish_storage_in_time(options, tmp_path, lines.append, deadline) == {
            "checkpoints": None, "env": None}
        assert time.monotonic() < deadline
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)

    assert any("before the time limit" in line for line in lines)
    assert journal_bytes(journal) == b'{"kind":"run_started"}\n'
    assert (journal / "blobs" / f"{digest}.zlib").is_file()
    assert not list(journal.glob("*.tmp"))


@pytest.mark.parametrize("late", ["before", "during"])
def test_a_limit_that_passes_around_storage_work_keeps_the_result(tmp_path, monkeypatch, late):
    import signal
    import time

    journal, _digest = _stopped_run(tmp_path)
    options, lines, clock = _options(tmp_path, 60.0), [], time.monotonic

    def pass_the_limit():  # by the clock, and an alarm that is set goes off
        monkeypatch.setattr(time, "monotonic", lambda: clock() + 60.0)
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            signal.setitimer(signal.ITIMER_REAL, 0.01)
        time.sleep(0.1)

    def blocked(*_args, **_kwargs):  # like a slow fsync: the alarm is delivered afterwards
        signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGALRM])
        try:
            pass_the_limit()
        finally:  # another thread can take the alarm, so its handler can raise in here
            signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGALRM])

    if late == "during":
        monkeypatch.setattr(runner, "finish_run_storage", blocked)
    with runner._wall_deadline(options):
        deadline = runner._end_run_limit(options)
        if late == "before":
            pass_the_limit()
        assert runner._finish_storage_in_time(options, tmp_path, lines.append, deadline) == {
            "checkpoints": None, "env": None}
        assert time.monotonic() > deadline
    assert any("before the time limit" in line for line in lines)
    assert (journal / "events.jsonl").is_file()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, runner.Terminated])
def test_an_interrupt_during_storage_work_keeps_the_result(tmp_path, monkeypatch, interrupt):
    journal, _digest = _stopped_run(tmp_path)
    _slow_storage(monkeypatch, interrupt=interrupt())
    lines = []
    assert runner._finish_storage_in_time(_options(tmp_path, None), tmp_path, lines.append, None) == {
        "checkpoints": None, "env": None}
    assert any("interrupted" in line for line in lines)
    assert (journal / "events.jsonl").is_file() and not list(journal.glob("*.tmp"))


@pytest.mark.parametrize("when", ["before", "after"])
def test_ctrl_c_at_any_file_step_of_storage_work_loses_no_record(tmp_path, monkeypatch, when):
    import os
    import zlib

    from stateframe import request_records
    from stateframe.engine.kernel_journal_store import open_journal
    from stateframe.engine.kernel_measurement import _read_journal_blob

    real = {name: getattr(os, name) for name in ("fsync", "link", "replace", "rename", "unlink")}
    requests = {f"{n:04d}.json": json.dumps({"messages": [f"turn {n}"]}).encode() for n in (1, 2)}
    second = b'{"text":"more evidence"}'
    interrupted = []

    def compact(run, stop_at):
        """Interrupt the numbered file step; return whether the work got that far."""
        steps = 0

        def step(name):
            def call(*args, **kwargs):
                nonlocal steps
                steps += 1
                now = steps == stop_at
                if now and when == "before":
                    raise KeyboardInterrupt
                try:
                    return real[name](*args, **kwargs)
                finally:
                    if now:  # also after a step that failed, such as removing a file that is already gone
                        raise KeyboardInterrupt
            return call

        lines = []
        with monkeypatch.context() as patch:
            for name in real:
                patch.setattr(os, name, step(name))
            assert runner._finish_storage_in_time(_options(tmp_path, None), run, lines.append, None) == {
                "checkpoints": None, "env": None}
        assert not any("warning" in line for line in lines)
        return any("was interrupted" in line for line in lines)

    for stop_at in range(1, 200):
        run = tmp_path / str(stop_at)
        run.mkdir()
        journal, digest = _stopped_run(run)
        other = hashlib.sha256(second).hexdigest()
        (journal / "blobs" / f"{other}.zlib").write_bytes(zlib.compress(second))
        (run / "requests").mkdir()
        for name, data in requests.items():
            (run / "requests" / name).write_bytes(data)

        def check(run=run, journal=journal, digest=digest, other=other):
            with open_journal(journal) as source:
                assert source.read() == '{"kind":"run_started"}\n'
            assert _read_journal_blob(journal / "events.jsonl", digest) == b'{"text":"evidence"}'
            assert _read_journal_blob(journal / "events.jsonl", other) == second
            assert request_records.list_request_records(run) == sorted(requests)
            assert {name: request_records.read_request_record(run, name) for name in requests} == requests

        if not compact(run, stop_at):
            break
        interrupted.append(stop_at)
        check()
        assert not compact(run, 0)  # the next pass finishes the work
        check()
        assert not list((journal / "blobs").glob("*.zlib")) and not list((run / "requests").iterdir())
    else:
        pytest.fail("storage work did not end")
    assert len(interrupted) > 10, interrupted


@pytest.mark.parametrize(("result", "stopped"), [
    ("RESPONSE_BUDGET_EXHAUSTED", True), ("STOPPED_INCOMPLETE", True), ("CANCELLED", True), ("CRASHED", True),
    ("SUBMITTED", False)])
def test_a_stopped_run_says_that_it_compacts_before_the_work_starts(tmp_path, monkeypatch, result, stopped):
    journal, _digest = _stopped_run(tmp_path)
    (tmp_path / "engine-result.json").write_text(json.dumps({"result": {"result": result}}))
    lines, seen = [], []
    real = storage_gc.seal_measurements

    def seal(*args, **kwargs):
        seen.append(list(lines))
        return real(*args, **kwargs)

    monkeypatch.setattr(storage_gc, "seal_measurements", seal)
    runner._finish_storage_in_time(_options(tmp_path, None), tmp_path, lines.append, None)

    notice = ["Compacting the run's records to save disk space. Ctrl-C skips the rest; nothing is lost."]
    # A finished run also removes its environment, and this made-up one gives a warning.
    assert [[line for line in before if not line.startswith("warning:")] for before in seen] == [
        notice if stopped else []]
    assert (journal / "events.jsonl.xz").is_file()


def test_no_compacting_notice_when_the_time_limit_has_already_passed(tmp_path):
    _stopped_run(tmp_path)
    lines = []
    runner._finish_storage_in_time(_options(tmp_path, None), tmp_path, lines.append, 0.0)
    assert len(lines) == 1 and "before the time limit" in lines[0]


def test_repeated_request_strings_are_scanned_once_and_a_new_secret_is_still_found(monkeypatch):
    from stateframe import request_records
    from stateframe.engine import kernel_checkpoint

    monkeypatch.setattr(kernel_checkpoint, "_SECRETS", [])
    scanned = []
    real = kernel_checkpoint._check_registered_secrets

    def counting(data, *args, **kwargs):
        scanned.append(bytes(data))
        return real(data, *args, **kwargs)

    monkeypatch.setattr(kernel_checkpoint, "_check_registered_secrets", counting)
    records = {f"{n:04d}.json": json.dumps({"messages": ["repeated text", f"turn {n}"]}).encode()
               for n in range(1, 6)}
    strings = request_records._CleanStrings()
    request_records._check_bundle_records(records, strings)
    request_records._check_bundle_records(records, strings)
    assert scanned.count(b"repeated text") == 1

    kernel_checkpoint._SECRETS.append(b"repeated text")
    with pytest.raises(request_records.RequestRecordsError):
        request_records._check_bundle_records(records, strings)
