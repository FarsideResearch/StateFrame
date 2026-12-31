from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from _hero_profile import worker_profile
from _journal import measurement_events
from engine_run import run_monitored
from tools.immediate_baseline import baseline_checkout  # noqa: F401 (pytest fixture)

from stateframe import chat, profiles, runner
from stateframe.endpoint import Endpoint as StateFrameEndpoint

from ._support import ROOT, Case, Endpoint, environment, read_requests, run_case, scaled
from .test_resume_completion import _interrupted_run

pytestmark = pytest.mark.host_sandbox
TASK = 'Create answer.json with the JSON object {"answer":42}.'


def _script(path: Path, steps: list[dict]) -> Path:
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"},
                                "steps": steps}))
    return path


def _repo(path: Path) -> Path:
    path.mkdir()
    (path / "app.py").write_text("value = 1\n")
    return path


def _profile(work: Path, **switches: str) -> str:
    path = work / "profile.json"
    path.write_text(json.dumps({"schema": "stateframe-product-profile/1",
                                "switches": {**profiles.load(profiles.LOCAL), **switches}}))
    return str(path)


def _sent_hashes(run_dir: Path) -> tuple[str, ...]:
    rows = []
    for line in (run_dir / "engine.log").read_text().splitlines():
        if line.startswith("[sf] "):
            event = json.loads(line[5:])
            if event.get("kind") == "send":
                rows.append(event["request_sha256"])
    return tuple(rows)


def _create() -> dict:
    return {"tool": "file_create", "arguments": {
        "path": "answer.json", "content": "{\"answer\":42}\n"}}


def _done() -> dict:
    return {"tool": "done", "arguments": {"summary": "Created the requested file."}}


def _assert_check_only_done_refusals(case: Case, first_reply: int) -> None:
    """Bind each refusal to the preceding model DONE in its next request."""
    expected_replies = (
        "completion claim conflicts with a recorded red check",
        ("NEEDS_WORK PUBLIC_CHANGE_OUTSTANDING: [host] done refused: "
         "no product file has been changed yet; no check has passed"),
    )
    for index, expected in enumerate(expected_replies, first_reply):
        messages = case.requests[index]["messages"]
        latest = next(message for message in reversed(messages)
                      if message["role"] == "assistant" and message.get("tool_calls"))
        call, = latest["tool_calls"]
        assert call["function"]["name"] == "done"
        assert json.loads(call["function"]["arguments"]) == _done()["arguments"]
        reply, = (message for message in messages
                  if message["role"] == "tool" and message["tool_call_id"] == call["id"])
        assert expected in reply["content"]


def _assert_submitted(run_dir: Path, *, check_outcome="not_run") -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["engine_result"] == "SUBMITTED"
    if check_outcome is not None:
        assert summary["check_outcome"] == check_outcome
    assert summary["engine_terminal"]["submission"]["stored"] is True
    assert summary["candidate_files_written"] == ["answer.json"]
    return summary


def test_file_create_submits_and_preserves_bytes_until_first_done(tmp_path):
    repo = _repo(tmp_path / "repo")
    script = _script(tmp_path / "create_done.json", [_create(), _done()])
    case = run_case(tmp_path, str(script), repo=repo, task=TASK,
                    flags=("--shell", "off"), default_test_cmd=False)

    # No tests and no check: the host verifies the named output (exists, parses) as acceptance.
    summary = _assert_submitted(case.run_dir, check_outcome="pass")
    assert summary["check_source"] == "acceptance"
    assert summary["acceptance"]["host_total"] == summary["acceptance"]["host_passed"] >= 1
    assert case.process.returncode == 0, case.process.stdout + case.process.stderr
    assert summary["engine_terminal"]["done_facts"]["no_host_checks"] is True
    assert len(_sent_hashes(case.run_dir)) == 2


@pytest.mark.parametrize("delivery_mode", ("on", "off"))
def test_nested_markdown_create_submits_on_first_done(tmp_path, delivery_mode):
    repo = _repo(tmp_path / "repo")
    path = "notes/answer.md"
    create = {"tool": "file_create", "arguments": {"path": path, "content": "# Answer\n"}}
    script = _script(tmp_path / "nested.json", [create, _done()])
    profile = _profile(tmp_path, STATEFRAME_DELIVERY_CONTRACT=delivery_mode)
    case = run_case(tmp_path, str(script), repo=repo, task=f"Create {path} with '# Answer'.",
                    flags=("--shell", "off", "--profile", profile), default_test_cmd=False)

    spec = json.loads((case.run_dir / "spec.json").read_text())
    assert spec["environment"]["STATEFRAME_DELIVERY_CONTRACT"] == delivery_mode
    assert f"created {path}" in json.dumps(case.requests[1]["messages"])
    assert len(case.requests) == 2, [
        message["content"] for request in case.requests[2:] for message in request["messages"]
        if message["role"] == "tool" and "done refused" in message["content"]
    ]
    assert case.summary["engine_result"] == "SUBMITTED", case.process.stderr
    assert case.summary["candidate_files_written"] == [path]


def test_done_submit_off_requests_match_base(tmp_path, baseline_checkout):  # noqa: F811 (pytest fixture)
    script = _script(tmp_path / "create_done.json", [_create(), _done()])
    baseline_src = baseline_checkout / "src"
    baseline_env = {"PYTHONPATH": os.pathsep.join(map(str, (
        baseline_src, baseline_src / "stateframe" / "engine")))}
    bodies = []
    for name, tree, env in (("base", baseline_checkout, baseline_env), ("current", ROOT, {})):
        work = tmp_path / name
        work.mkdir()
        profile = worker_profile(tree, reference=baseline_checkout)
        profile["switches"]["STATEFRAME_DONE_IS_SUBMIT"] = "off"
        profile_path = work / "profile.json"
        profile_path.write_text(json.dumps(profile))
        # Name the output so both action menus authorize the scripted creation.
        case = run_case(work, str(script), repo=_repo(work / "repo"), task=TASK,
                        flags=("--shell", "off", "--profile", str(profile_path), "--max-turns", "3"),
                        default_test_cmd=False,
                        env_overrides=env)
        spec = json.loads((case.run_dir / "spec.json").read_text())
        assert spec["environment"]["STATEFRAME_DONE_IS_SUBMIT"] == "off"
        assert len(case.requests) == 3, (name, case.summary)
        # Since 0.12.2 a run with this setting off refuses the offered file_create. That is a fault of its own; this test
        # only checks that the two releases send the same requests.
        reply, = (message["content"] for message in case.requests[1]["messages"] if message["role"] == "tool")
        assert "unavailable under this turn's tool authority" in reply, (name, reply)
        assert not (case.run_dir / "workspace/answer.json").exists()
        wire = tuple(path.read_bytes() for path in sorted((case.run_dir / "wire").glob("*.request.json")))
        assert len(wire) == 3
        assert tuple(hashlib.sha256(body).hexdigest() for body in wire) == _sent_hashes(case.run_dir)
        bodies.append(wire)

    assert bodies[0] == bodies[1]


@pytest.mark.parametrize("coverage, refusal", [
    (None, "NEEDS_WORK PUBLIC_CHANGE_OUTSTANDING: No files changed. Change a file, verify, then call done again."),
    ("off", "done refused: no product file has been changed yet; no check has passed"),
], ids=("shipped", "coverage-off"))
def test_done_refuses_after_tool_deletes_created_file(tmp_path, coverage, refusal):
    delete = {"tool": "file_delete", "arguments": {"path": "answer.json"}}
    script = _script(tmp_path / "create_delete.json", [_create(), delete, _done()])
    case = run_case(tmp_path, str(script), repo=_repo(tmp_path / "repo"),
                    task="Create answer.json and remove it again.",
                    flags=("--shell", "off", "--max-turns", "4"), default_test_cmd=False,
                    env_overrides={"STATEFRAME_GREEN_PARTIAL_DONE": coverage} if coverage else None)

    case.assert_reply("file_delete applied. answer.json")
    assert len(case.requests) == 4, case.summary
    assert any(message["role"] == "tool" and refusal in message["content"]
               for message in case.requests[-1]["messages"])
    assert case.summary["engine_result"] == "RESPONSE_BUDGET_EXHAUSTED"
    assert "submission" not in case.summary["engine_terminal"]
    assert case.summary["check_outcome"] == "not_run"
    assert case.summary["candidate_files_written"] == []
    assert not (case.run_dir / "workspace" / "answer.json").exists()


def test_done_refuses_after_failing_host_check_writes_file(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "verify.sh").write_text(
        "set -e\nprintf '{}\\n' > check-output.json\necho 'check wrote check-output.json'\nexit 1\n")
    check = {"tool": "run_tests", "arguments": {"target": ""}}
    # The red-check veto holds the first done. The next done must still refuse
    # to accept check output as a product change.
    script = _script(tmp_path / "check_done.json", [check, _done(), _done()])
    case = run_case(tmp_path, str(script), repo=repo, task="Run the repository check.",
                    flags=("--shell", "off", "--check-cmd", "sh verify.sh", "--max-turns", "4"),
                    default_test_cmd=False)

    case.assert_reply("check exit 1")
    case.assert_reply("check wrote check-output.json")
    _assert_check_only_done_refusals(case, first_reply=2)
    assert case.summary["provider_sends"] == len(case.requests) == 4
    assert case.summary["engine_result"] == "RESPONSE_BUDGET_EXHAUSTED"
    assert case.summary["check_outcome"] == "fail"
    assert "submission" not in case.summary["engine_terminal"]
    assert case.summary["candidate_files_written"] == ["check-output.json"]
    workspace = case.run_dir / "workspace"
    assert (workspace / "app.py").read_bytes() == b"value = 1\n"
    assert (workspace / "check-output.json").read_bytes() == b"{}\n"


def test_host_check_output_survives_a_genuine_repair(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "verify.sh").write_text("printf 'completed\\n' > check-output.txt\n"
                                    "grep -qx 'value = 2' app.py\n")
    # The baseline check is recorded red, so the completion skeptic refuses the first done once
    # before the public-change gate is consulted; the second done is the one assessed NEEDS_WORK.
    script = _script(tmp_path / "repair.json", [
        _done(), _done(),
        {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": "value = 1",
                                               "new_str": "value = 2"}},
        {"tool": "run_tests", "arguments": {"target": "app.py"}},
        _done(),
    ])
    case = run_case(tmp_path, str(script), repo=repo, task="Update app.py to set value to 2.",
                    flags=("--target", "app.py", "--check-cmd", "sh verify.sh", "--max-turns", "5"),
                    default_test_cmd=False)

    _assert_check_only_done_refusals(case, first_reply=1)
    assert case.process.returncode == 0, case.process.stdout + case.process.stderr
    assert case.summary["engine_result"] == "SUBMITTED"
    assert case.summary["engine_terminal"]["submission"]["stored"] is True
    assert case.summary["check_outcome"] == "pass"
    assert (case.run_dir / "workspace" / "check-output.txt").read_text() == "completed\n"
    assert (case.run_dir / "workspace" / "app.py").read_text() == "value = 2\n"
    assert {"app.py", "check-output.txt"} == set(case.summary["candidate_files_written"])
    rows = measurement_events(case.run_dir)
    rebuilds = [row for row in rows if row["kind"] == "turn_contract_rebuilt"]
    assert [(row["phase"], row["rebuild_attempt"]) for row in rebuilds] == [("prepare", 1)]
    assert case.summary["provider_sends"] == len(case.requests) == 5
    assert [row["outcome"] for row in rows if row["kind"] == "public_change_assessed"] == [
        "NEEDS_WORK", "COVERED",
    ]


def test_pytest_written_output_cannot_acknowledge_an_unmade_repair(tmp_path):
    from _journal import measurement_events

    repo = _repo(tmp_path / "repo")
    (repo / "tests").mkdir()
    (repo / "tests/test_app.py").write_text(
        "from pathlib import Path\nfrom app import value\n\n"
        "def test_value():\n"
        "    Path('check-output.txt').write_text('test ran\\n')\n"
        "    assert value == 2\n")
    script = _script(tmp_path / "pytest-repair.json", [
        _done(), _done(),
        {"tool": "str_replace", "arguments": {
            "path": "app.py", "old_str": "value = 1", "new_str": "value = 2"}},
        _done(),
    ])
    # Exercise file-operation coverage independently of the visible verdict gate.
    profile = _profile(tmp_path, STATEFRAME_HONEST_SUBMIT_VISIBLE_GATE="off")
    case = run_case(tmp_path, str(script), repo=repo, task="Update app.py to set value to 2.",
                    flags=("--target", "app.py", "--check", "tests/test_app.py",
                           "--profile", profile, "--max-turns", "4"), default_test_cmd=False)

    assert case.process.returncode == 0, case.process.stdout + case.process.stderr
    assert case.summary["engine_result"] == "SUBMITTED"
    assert case.summary["check_outcome"] == "pass"
    assert {"app.py", "check-output.txt"} <= set(case.summary["candidate_files_written"])
    assert (case.run_dir / "workspace" / "check-output.txt").read_text() == "test ran\n"
    rows = measurement_events(case.run_dir)
    assert [row["outcome"] for row in rows if row["kind"] == "public_change_assessed"] == [
        "NEEDS_WORK", "NEEDS_WORK", "COVERED",
    ]


def test_resume_replays_applied_file_create_before_done(tmp_path):
    _repo_path, run_dir, expected = _interrupted_run(
        tmp_path, script_name="file_create_resume.script.json", task=TASK, pause_at=2)
    second = _script(tmp_path / "done_only.json", [_done()])

    with Endpoint(second) as endpoint:
        resumed = run_monitored(
            [sys.executable, "-m", "stateframe", "resume", str(run_dir),
             "--endpoint", endpoint.url, "--model", "scripted", "--quiet"],
            capture_output=True, text=True, env=environment(),
            expected_seconds=scaled(240), check=False)

    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    _assert_submitted(run_dir, check_outcome=None)
    actual = read_requests(run_dir)[1]
    assert actual["messages"] == expected["messages"]
    assert actual["tools"] == expected["tools"]


def test_chat_task_submits_applied_file_create(tmp_path):
    repo = _repo(tmp_path / "repo")
    script = _script(tmp_path / "chat.json", [_create(), _done()])

    with Endpoint(script) as endpoint:
        base = runner.RunOptions(
            repo=repo, task="", endpoint=StateFrameEndpoint.from_args(endpoint.url, "scripted", None),
            max_turns=4, quiet=True, no_project_hooks=True,
            # The hosted default asks for a 262144-token server slot; the scripted endpoint offers 65536.
            profile=profiles.LOCAL,
            # Name the test interpreter like run_case's --test-python: the launchers put StateFrame's own
            # venv first on PATH, and the host refuses to guess that environment as the project's.
            test_python=sys.executable,
        )
        session = chat.Session(repo=repo, home=tmp_path / "session", base=base)
        session.start(printer=lambda *_: None)
        record = session.run_task(TASK, printer=lambda *_: None)

    assert record.result == "SUBMITTED", record.error
    assert record.kept is True
    run_dir = Path(record.run_dir)
    # No tests and no check: the host verifies the named output as acceptance (as in the run path).
    summary = _assert_submitted(run_dir, check_outcome="pass")
    assert summary["check_source"] == "acceptance"
    assert len(_sent_hashes(run_dir)) == 2
