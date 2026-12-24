"""A run that stopped because something else changed a file can be resumed; other such stops cannot.

Whole runs of the public command. The engine child reports twice in a row that a request must be
built again from the same sources, which ends the run before the second request is sent. In one
case another program writes to the working copy at that moment. The last tests also change the
user's own project between the stop and the resume of an ``--in-place`` run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from engine_run import run_monitored
from tests.test_request_seal_wire_form import _run_scripted

pytestmark = pytest.mark.host_sandbox
PROFILES = {
    "r2hc3": ((), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}
STEPS = [
    {"tool": "read", "arguments": {"path": "app.py"}},
    {"tool": "done", "arguments": {"summary": "VALUE is seven."}},
]


def _stopped_run(tmp_path: Path, profile: str, *, outside_change: bool, steps=STEPS,
                 more_flags: tuple[str, ...] = (), **options):
    flags, slots = PROFILES[profile]
    resources: dict[str, object] = {}
    process, run, _script = _run_scripted(
        tmp_path, strict=False, steps=steps, repeat_same_revision=2,
        write_other_file_on_repeat=outside_change, extra_flags=(*flags, *more_flags), slots=slots,
        resources_out=resources, **options)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["engine_result"] == "HARNESS_CONTRACT", process.stdout + process.stderr
    return process, run, summary, resources


def _resume(run: Path, resources: dict[str, object]):
    server = resources["server"]
    return run_monitored(
        [sys.executable, "-m", "stateframe", "resume", str(run), "--quiet",
         "--endpoint", f"http://127.0.0.1:{server.server_port}/v1"],
        env=resources["environment"], capture_output=True, text=True, expected_seconds=240,
        run_dir=run, check=False)


def _close(resources: dict[str, object]) -> None:
    server = resources["server"]
    server.shutdown()
    server.server_close()
    resources["wrapper_directory"].cleanup()


@pytest.fixture(autouse=True)
def _provider_key(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "sentinel-key-value-0123456789abcdef")


@pytest.mark.parametrize("profile", PROFILES)
def test_a_stop_caused_by_an_outside_change_is_resumed_and_finishes(tmp_path, profile):
    # Stop before the third request, so that a checkpoint with a recorded request behind it exists.
    process, run, summary, resources = _stopped_run(
        tmp_path, profile, outside_change=True, steps=[STEPS[0], *STEPS], repeat_after_decisions=2)
    try:
        assert f"stateframe resume {run}" in process.stdout + process.stderr
        assert summary["engine_terminal"]["stop_cause"] == "workspace_changed"
        assert summary["engine_terminal"]["stop_files"] == ["notes.txt"]
        assert summary["engine_error_reason"].startswith("notes.txt in the working copy kept changing")
        saved = sorted(path.name for path in (run / "checkpoints").glob("*"))
        resumed = _resume(run, resources)
        after = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert after["engine_result"] == "SUBMITTED", resumed.stdout + resumed.stderr
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        # The change is not repeated, so the user is told which file it was and where it is kept.
        note = next(line for line in (resumed.stdout + resumed.stderr).splitlines()
                    if "(notes.txt) are not part of it" in line)
        kept = Path(note.rsplit(" is in ", 1)[1].rstrip("."))
        assert (kept / "notes.txt").read_text(encoding="utf-8").startswith("entry ")
        assert not (run / "workspace/notes.txt").exists()
        assert saved, process.stdout + process.stderr
    finally:
        _close(resources)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_stop_that_would_repeat_stays_refused(tmp_path, profile):
    process, run, summary, resources = _stopped_run(tmp_path, profile, outside_change=False)
    try:
        assert "stop_cause" not in summary["engine_terminal"]
        assert "stateframe resume" not in process.stdout + process.stderr
        assert not (run / "checkpoints").exists()
        resumed = _resume(run, resources)
        assert resumed.returncode == 2
        assert "would stop at the same point" in resumed.stdout + resumed.stderr
    finally:
        _close(resources)


EDIT_STEPS = [
    {"tool": "read", "arguments": {"path": "app.py"}},
    {"tool": "str_replace", "arguments": {
        "path": "app.py", "old_str": "VALUE = 7", "new_str": "VALUE = 7\nLIMIT = 20"}},
    {"tool": "file_create", "arguments": {"path": "extra.py", "content": "EXTRA = 1\n"}},
    {"tool": "done", "arguments": {"summary": "Added LIMIT and extra.py."}},
]
RUN_VERSION = "VALUE = 7\nLIMIT = 20\n"
USER_TEXT = "VALUE = 7\n# written by the user after the stop\n"


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("user_file", ["app.py", "extra.py", "own.py"])
def test_resume_never_overwrites_what_the_user_wrote_in_the_project(tmp_path, profile, user_file):
    """app.py is edited by the run too, extra.py is created by the run too, own.py is the user's alone."""
    process, run, summary, resources = _stopped_run(
        tmp_path, profile, outside_change=True, steps=EDIT_STEPS, more_flags=("--in-place",),
        task="Add LIMIT = 20 to app.py and create extra.py with EXTRA = 1.")
    try:
        repo = tmp_path / "repo"
        assert summary["engine_terminal"]["stop_files"] == ["notes.txt"]
        assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 7\n"
        (repo / user_file).write_text(USER_TEXT, encoding="utf-8")
        (run / "workspace/app.py").write_text(USER_TEXT, encoding="utf-8")
        resumed = _resume(run, resources)
        output = resumed.stdout + resumed.stderr
        after = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert after["engine_result"] == "SUBMITTED", output
        assert (repo / user_file).read_text(encoding="utf-8") == USER_TEXT, output
        assert "(notes.txt) are not part of it" in output
        # A change made in the run's own copy after the stop is kept with the stopped attempt.
        assert (run / "attempts/1/workspace/app.py").read_text(encoding="utf-8") == USER_TEXT
        if user_file == "own.py":
            assert resumed.returncode == 0, output
            assert after["applied_in_place"] == ["app.py", "extra.py"]
            assert (repo / "app.py").read_text(encoding="utf-8") == RUN_VERSION
            return
        # Nothing is applied, not even the file without a conflict, and the message names the file.
        assert resumed.returncode == 2, output
        assert not after.get("applied_in_place"), output
        assert f"apply error: refusing --in-place: {user_file} (" in output
        untouched = "extra.py" if user_file == "app.py" else "app.py"
        assert (not (repo / "extra.py").exists() if untouched == "extra.py"
                else (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 7\n")
        assert "+LIMIT = 20" in (run / "final.diff").read_text(encoding="utf-8")
    finally:
        _close(resources)
