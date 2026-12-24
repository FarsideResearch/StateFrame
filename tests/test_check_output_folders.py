"""A check may write build output into folders the working copy leaves out by name. The run still finishes."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from _timeouts import scaled
from acceptance._support import environment, run_case

OUTPUT = {"build": "build/lib/pkg/out.py", "dist": "dist/pkg-1.whl", "eggs": ".eggs/tool/tool.py",
          "egg-info": "pkg.egg-info/PKG-INFO", "node_modules": "node_modules/pkg/index.js", "none": None}
PROFILES = {"r2hc3": (("--profile", "r2hc3"), 65536),
            "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), 262144)}
COMMANDS = {"generic": "python check.py", "pytest": "python -m pytest -q test_value.py"}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c",
                    "commit.gpgsign=false", *args], cwd=repo, check=True, capture_output=True)


def _run(tmp_path: Path, output: str | None, command: str, profile: str, *, write: list[str] | None = None,
         extra: dict[str, str] | None = None, first: tuple[dict, ...] = (),
         last: tuple[dict, ...] = (), env: dict[str, str] | None = None):
    repo = tmp_path / "repo"
    repo.mkdir()
    write = write if write is not None else [] if output is None else [
        # Other bytes each time, as real build output has.
        f"p = pathlib.Path({output!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(str(time.time_ns()))"]
    body = ["import pathlib, time", *write, "import app", "assert app.VALUE == 2"]
    files = {"app.py": "VALUE = 1\n", "check.py": "\n".join(body) + "\n",
             "test_value.py": "def test_value():\n    " + "\n    ".join(body) + "\n"}
    files.update(extra or {})
    for name, text in files.items():
        (repo / name).write_text(text)
    _git(repo, "init", "-q")
    _git(repo, "add", *files)
    _git(repo, "commit", "-qm", "start")
    steps = [*first, {"tool": "run_tests", "arguments": {}},
             {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"}},
             {"tool": "run_tests", "arguments": {}}, {"tool": "done", "arguments": {"summary": "VALUE is 2."}}, *last]
    flags, slot = PROFILES[profile]
    script = tmp_path / "steps.json"
    script.write_text(json.dumps({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"},
                                  "slots": [slot]}))
    case = run_case(tmp_path, str(script), repo=repo, task="Set VALUE to 2 in app.py.", default_test_cmd=False,
                    flags=(*flags, "--test-cmd", command, "--in-place"),
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef", **(env or {})})
    return repo, case, len(steps)


def _evidence(case) -> str:
    summary = case.summary or {}
    out = case.process.stdout
    error = out[out.find("engine error"):][:400] if "engine error" in out else ""
    replies = [str(message.get("content"))[:900] for request in case.requests[-1:] for message in request["messages"]
               if message.get("role") == "tool"][-4:]
    return (f"RESULT engine={summary.get('engine_result')} exit={case.process.returncode} "
            f"requests={len(case.requests)} files={summary.get('files_changed')} {error}\n"
            + "\n--- reply\n".join(replies) + f"\n{case.process.stderr[-800:]}")


@pytest.mark.host_sandbox
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("folder", OUTPUT)
def test_a_check_that_writes_build_output_does_not_stop_the_run(tmp_path, folder, command, profile):
    output = OUTPUT[folder]
    repo, case, steps = _run(tmp_path, output, COMMANDS[command], profile)
    summary, evidence = case.summary or {}, _evidence(case)
    assert case.process.returncode == 0, evidence
    assert summary["files_changed"] == summary["applied_in_place"] == ["app.py"], evidence
    assert len(case.requests) == steps, evidence
    assert output is None or not (repo / output).exists(), evidence


DONE = {"tool": "done", "arguments": {"summary": "VALUE is 2."}}


@pytest.mark.host_sandbox
def test_the_model_and_the_user_hear_once_of_a_file_that_is_not_delivered(tmp_path):
    """The agent puts a helper into build/. The final check has only the delivered files, so it fails: that is true."""
    helper = {"tool": "file_create", "arguments": {"path": "build/helper.py", "content": "LIMIT = 3\n"}}
    repo, case, steps = _run(tmp_path, None, COMMANDS["pytest"], "r2hc3", first=(helper,), last=(DONE,), write=[
        "namespace = {}", "exec(pathlib.Path('build/helper.py').read_text(), namespace)",
        "assert namespace['LIMIT'] == 3"])
    assert len(case.requests) == steps and case.summary["engine_result"] == "SUBMITTED", _evidence(case)
    assert case.process.returncode == 1 and case.summary["check_outcome"] == "fail", _evidence(case)
    told = [message for message in case.requests[-1]["messages"]
            if message.get("role") == "tool" and "the tests read build/helper.py" in str(message.get("content"))]
    assert len(told) == 1, _evidence(case)
    assert case.summary["undelivered_test_inputs"] == ["build/helper.py"], _evidence(case)
    assert "the tests read files that are not part of the delivered change: build/helper.py\n" in case.process.stdout
    assert not (repo / "build").exists()


# Loaded by the command line's own process: the final check ends and its processes cannot be confirmed gone.
UNCONFIRMED_CLEANUP = """
import sys
if "stateframe" in sys.orig_argv and "run" in sys.orig_argv:
    from stateframe import runner
    check = runner.run_test_cmd

    def run_test_cmd(command, cwd, *args, **kwargs):
        if (cwd / "app.py").read_text() != "VALUE = 2\\n":
            return check(command, cwd, *args, **kwargs)
        raise runner.CheckCleanupUnverified("still running: node (pid 71)")

    runner.run_test_cmd = run_test_cmd
"""


@pytest.mark.host_sandbox
@pytest.mark.parametrize("helper", (True, False))
def test_the_refusal_after_an_unconfirmed_cleanup_names_the_undelivered_files_too(tmp_path, helper):
    """The user is told to apply the change and run the check, so he must know why that check can fail."""
    patch = tmp_path / "patch"
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(UNCONFIRMED_CLEANUP)
    create = {"tool": "file_create", "arguments": {"path": "build/helper.py", "content": "LIMIT = 3\n"}}
    repo, case, steps = _run(
        tmp_path, None, COMMANDS["pytest"], "r2hc3", first=(create,) if helper else (), last=(DONE,) if helper else (),
        write=["assert 'LIMIT' in pathlib.Path('build/helper.py').read_text()"] if helper else [],
        env={"PYTHONPATH": os.pathsep.join((str(patch), environment()["PYTHONPATH"]))})
    output = case.process.stdout + case.process.stderr
    assert len(case.requests) == steps and case.process.returncode == 2, _evidence(case)
    assert "still running: node (pid 71)" in output and "Then apply the change and run your check yourself" in output
    told = ("Your check may fail then: the tests read files that are not part of the delivered change: "
            "build/helper.py\n")
    assert (told in output) is helper, output[-3000:]
    assert ("Your check may fail" in output) is helper
    assert (repo / "app.py").read_text() == "VALUE = 1\n"


@pytest.mark.host_sandbox
@pytest.mark.parametrize("path", ("build/out.txt", "node_modules/pkg/index.js", "pkg.egg-info/PKG-INFO"))
def test_one_test_writes_output_and_another_reads_it(tmp_path, path):
    """The writer is a program the test starts, as an install or a build is, so no test run is seen writing."""
    reader = "import pathlib\n\n\ndef test_{0}():\n    path = pathlib.Path({1!r})\n    {2}\n"
    program = (f"import pathlib, time; p = pathlib.Path({path!r}); p.parent.mkdir(parents=True, exist_ok=True); "
               "p.write_text(str(time.time_ns()))")
    build = path.startswith("build/")
    _repo, case, steps = _run(tmp_path, None, "python -m pytest -q", "r2hc3", last=(DONE,) if build else (), extra={
        # The first one meets the file of an earlier check run, the last one that of this run.
        "test_a.py": reader.format("early", path, "assert not path.exists() or int(path.read_text())"),
        "test_m.py": ("import subprocess, sys\n\n\ndef test_write():\n"
                      f"    subprocess.run([sys.executable, '-c', {program!r}], check=True)\n"),
        "test_z.py": reader.format("late", path, "assert int(path.read_text())")})
    assert case.process.returncode == 0 and len(case.requests) == steps, _evidence(case)
    assert case.summary["applied_in_place"] == ["app.py"], _evidence(case)
    assert case.summary.get("undelivered_test_inputs") == ([path] if build else None), _evidence(case)


@pytest.mark.host_sandbox
def test_the_agent_can_create_move_and_delete_files_in_a_build_folder(tmp_path):
    first = ({"tool": "file_create", "arguments": {"path": "build/one.py", "content": "ONE = 1\n"}},
             {"tool": "file_move", "arguments": {"source": "build/one.py", "destination": "build/two.py"}},
             {"tool": "file_delete", "arguments": {"path": "build/two.py"}})
    _repo, case, steps = _run(tmp_path, None, COMMANDS["pytest"], "r2hc3", first=first)
    assert case.process.returncode == 0 and len(case.requests) == steps, _evidence(case)
    assert case.summary["applied_in_place"] == ["app.py"], _evidence(case)
    assert not (case.run_dir / "workspace" / "build" / "two.py").exists()


@pytest.mark.host_sandbox
def test_the_name_of_a_private_file_is_not_told(tmp_path):
    program = "import os; os.makedirs('conf', exist_ok=True); open('conf/inv' + 'ented.pem', 'w').write('k')"
    _repo, case, steps = _run(tmp_path, None, COMMANDS["pytest"], "r2hc3", write=[
        "import subprocess, sys", f"subprocess.run([sys.executable, '-c', {program!r}], check=True)",
        "assert pathlib.Path('conf/inv' + 'ented.pem').read_text() == 'k'"])
    assert case.process.returncode == 0 and len(case.requests) == steps, _evidence(case)
    assert "invented.pem" not in json.dumps(case.requests) + case.process.stdout
    assert "undelivered_test_inputs" not in case.summary


@pytest.mark.host_sandbox
def test_a_stop_between_the_two_done_calls_resumes(tmp_path, monkeypatch):
    """The replay sends the request after the message again, byte for byte."""
    from acceptance import test_resume_completion as resume
    from acceptance._support import PYTHON, Endpoint, run_monitored

    monkeypatch.setenv("STATEFRAME_CHECKPOINT", "off")
    start = resume.start_monitored
    monkeypatch.setattr(resume, "start_monitored", lambda command, **options: start(
        [COMMANDS["pytest"] if word.startswith("python -m unittest") else word for word in command], **options))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 1\n")
    (repo / "test_value.py").write_text(
        "import pathlib\n\nimport app\n\n\ndef test_value():\n    assert app.VALUE == 2\n"
        "    assert 'LIMIT' in pathlib.Path('build/helper.py').read_text()\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    steps = [{"tool": "file_create", "arguments": {"path": "build/helper.py", "content": "LIMIT = 3\n"}},
             {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"}},
             {"tool": "run_tests", "arguments": {}}, DONE, DONE]
    script = tmp_path / "steps.json"
    script.write_text(json.dumps({"model": "scripted", "steps": steps, "tokenize": {"mode": "ok"}, "slots": [65536]}))
    _repo, run_dir, expected = resume._interrupted_run(
        tmp_path, repo=repo, script_name=str(script), task="Set VALUE to 2 in app.py.", pause_at=5)
    assert "the tests read build/helper.py" in json.dumps(expected["messages"])
    recorded = (run_dir / "wire" / "0005.request.json").read_bytes()
    script.write_text(json.dumps({"model": "scripted", "steps": [DONE], "tokenize": {"mode": "ok"}, "slots": [65536]}))
    with Endpoint(script) as rest:
        resumed = run_monitored(
            [PYTHON, "-m", "stateframe", "resume", str(run_dir), "--endpoint", rest.url, "--model", "scripted",
             "--quiet"], capture_output=True, text=True, env=environment(), expected_seconds=scaled(240), check=False)
    # The final check fails without the helper, as in the run that was not stopped.
    assert resumed.returncode == 1 and "(faithful replay)" in resumed.stdout, resumed.stdout + resumed.stderr
    assert "part of the delivered change: build/helper.py" in resumed.stdout
    assert (run_dir / "wire" / "0005.request.json").read_bytes() == recorded
    assert not (run_dir / "resume-divergence.json").exists()


@pytest.mark.host_sandbox
@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("name", ("made.py", "other.py"), ids=("new-source", "users-source"))
def test_a_check_that_writes_project_source_stays_visible(tmp_path, name, command):
    """Only left-out folders are ignored. A project file the check writes is part of the listed change."""
    write = [f"pathlib.Path({name!r}).write_text('X = 2\\n')"]
    repo, case, _steps = _run(tmp_path, None, COMMANDS[command], "r2hc3", write=write,
                              extra={"other.py": "X = 1\n"})
    assert case.process.returncode == 0, _evidence(case)
    assert case.summary["applied_in_place"] == ["app.py", name], _evidence(case)
    assert (repo / name).read_text() == "X = 2\n"


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "app.py").write_text("VALUE = 1\n")
    (tmp_path / "test_app.py").write_text("def test(): pass\n")
    return tmp_path


def _write(root: Path, name: str) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text("new\n")


@pytest.mark.parametrize("name", (
    "build/lib/out.py", "sub/dist/pkg.whl", "node_modules/m/index.js", "pkg.egg-info/PKG-INFO", "env/lib/x.py",
    "tests/build/x.py", "native.so", "id_rsa", "server.pem", ".eggs/tool.py", "coverage/index.html"))
def test_a_file_the_working_copy_leaves_out_changes_no_revision(workspace, name):
    from kernel_live_projection import WorkspaceViewStore, workspace_binding

    store = WorkspaceViewStore(workspace, "env")
    store.current_view()
    view, binding = store.current_view("external"), workspace_binding(workspace, "env")
    _write(workspace, name)
    assert workspace_binding(workspace, "env") == binding
    after = store.current_view("test")
    assert after.as_binding() == view.as_binding()


@pytest.mark.parametrize("name", ("app.py", "out/made.py", "src/builder/x.py", "distance/x.py", "build.py",
                                  "src/coverage/x.py", "environment/x.py"))
def test_a_changed_or_new_file_of_the_project_changes_the_revision(workspace, name):
    from kernel_live_projection import WorkspaceViewStore, workspace_binding

    store = WorkspaceViewStore(workspace, "env")
    before = store.current_view().product_revision
    assert workspace_binding(workspace, "env")["product_revision"] == before
    _write(workspace, name)
    assert name in workspace_binding(workspace, "env")["product_files"]
    assert store.current_view("external").product_revision != before
