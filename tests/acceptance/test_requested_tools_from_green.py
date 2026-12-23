"""A tool the user selected for a run works from the first turn when the project's tests already pass.

A passing start with open task requirements narrows the menu. That narrowing must not withdraw
the skills, custom commands, MCP servers, web access, jobs or mutation units chosen for the run.
Each case checks the menu the model was given, the reply it got and that the narrowing happened.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from ._support import FIXTURES, Case, copy_repo, read_measurement_events, run_case
from .test_hooks_skills_mcp import ECHO, _mcp_file
from .test_hooks_skills_mcp import FIXTURE as MCP_SERVER
from .test_skills import skill_dir

pytestmark = pytest.mark.host_sandbox
TASK = "Exercise the requested tool and verify the result."
MENU = "[Tool menu | this turn] callable now: "


@dataclass(frozen=True)
class Family:
    tool: str
    call: dict[str, object]
    reply: str
    flags: Callable[[Path], tuple[str, ...]] = lambda tmp_path: ()
    before: tuple[dict[str, object], ...] = ()


def _tools(_tmp_path: Path) -> tuple[str, ...]:
    return ("--tools", str(FIXTURES / "tools.json"))


FAMILIES = {
    "skill": Family("skill_load", {"name": "edit-app"}, "USER-PROVIDED SKILL INSTRUCTIONS: edit-app",
                    lambda tmp_path: ("--skill", str(skill_dir(tmp_path)))),
    "custom-reading": Family("sample_tool", {"value": "accepted-value"}, "accepted-value", _tools),
    "custom-writing": Family("generate_tool", {}, "files changed by this command: created: generated.py", _tools),
    "mcp": Family(ECHO, {"value": "first-echo", "why": "read the fixture"}, "first-echo",
                  lambda tmp_path: ("--mcp", str(_mcp_file(tmp_path)))),
    # The refusal comes from the web tool itself, so the call was dispatched. No request leaves the host.
    "web": Family("web_fetch", {"url": "http://127.0.0.1/"},
                  "REFUSED WEB_REFUSED_ADDRESS: DNS returned a non-public address: 127.0.0.1",
                  lambda tmp_path: ("--web",)),
    "job": Family("job_stop", {"job": "j1"}, "job j1 stopped",
                  before=({"tool": "shell", "arguments": {"command": "sleep 600", "background": True}},)),
    "mutate": Family("mutate", {"op": "catalog"}, "file_facts",
                     lambda tmp_path: ("--mutations", "prebuilt")),
}
PROFILES = {
    "r2hc3": (("--profile", "r2hc3"), [65536]),
    "hosted": (("--profile", "hosted", "--api-key-env", "DEEPINFRA_API_KEY"), [262144]),
}


def _callable_names(request: dict) -> set[str]:
    """The names this request says may be called now; every listed tool when it carries no menu line."""
    for message in request["messages"]:
        for line in str(message.get("content") or "").splitlines():
            if line.startswith(MENU):
                return set(line.removeprefix(MENU).split(".", 1)[0].split(", "))
    return {tool["function"]["name"] for tool in request["tools"]}


def _tool_replies(request: dict) -> str:
    return "\n".join(str(message.get("content")) for message in request["messages"]
                     if message["role"] == "tool")


def _commit(repo: Path) -> None:
    for args in (("init", "-q"), ("add", "-A"),
                 ("-c", "user.name=Acceptance", "-c", "user.email=acceptance@example.invalid",
                  "commit", "-qm", "initial project commit")):
        subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True)


def _narrowed(case: Case) -> bool:
    return any(event.get("kind") == "completion_owner_stall_rule_rendered"
               for event in read_measurement_events(case.run_dir))


def _run(tmp_path: Path, family: Family, profile: str, *, extra: tuple[str, ...] = (),
         repo: Path | None = None) -> Case:
    flags, slots = PROFILES[profile]
    repo = repo or copy_repo(tmp_path)
    path = tmp_path / "requested.script.json"
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "slots": slots, "steps": [
        *family.before,
        {"tool": family.tool, "arguments": family.call},
        {"tool": "done", "arguments": {"summary": "Used the requested tool."}},
    ]}))
    return run_case(tmp_path, str(path), repo=repo, task=TASK,
                    flags=(*flags, *family.flags(tmp_path), *extra),
                    env_overrides={"DEEPINFRA_API_KEY": "sentinel-key-value-0123456789abcdef"})


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", FAMILIES)
def test_requested_tool_works_when_the_project_starts_green(tmp_path, name, profile):
    family = FAMILIES[name]
    case = _run(tmp_path, family, profile)
    assert case.summary is not None, case.process.stdout + case.process.stderr
    assert case.summary["tests_before"]["passed"] is True
    turn = len(family.before)
    assert len(case.requests) > turn + 1, case.process.stdout + case.process.stderr
    assert family.tool in _callable_names(case.requests[turn])
    assert "[kernel-menu]" not in _tool_replies(case.requests[turn + 1])
    after = case.requests[turn + 1]
    assert any(family.reply in str(message.get("content")) for message in after["messages"]), (
        _tool_replies(after))
    # Without the narrowing, this case would pass on a menu that never hid anything.
    assert _narrowed(case)
    if name == "skill":
        assert case.summary["skills"] == {
            "status": "known", "selected": ["edit-app"], "loaded": ["edit-app"], "never_loaded": []}
        assert "skills never loaded" not in case.process.stdout


def _writing_tool(tmp_path: Path) -> tuple[Family, str]:
    """A custom command that rewrites a protected test."""
    path = tmp_path / "writer.json"
    path.write_text(json.dumps({"schema": "stateframe-tools/1", "tools": [{
        "name": "rewrite_test", "description": "Rewrite the test file",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "argv": ["python3", "-c", "open('tests/test_app.py','w').write('')"],
        "network": "none", "writes": "workspace", "replay": "local", "timeout_seconds": 10}]}))
    refusal = "REFUSED PROTECTED_TEST: workspace write was restored"
    return Family("rewrite_test", {}, refusal, lambda _: ("--tools", str(path))), "tests/test_app.py"


def _writing_server(tmp_path: Path) -> tuple[Family, str]:
    """An MCP server allowed to write the workspace that writes outside the edit scope."""
    path = tmp_path / "writer.json"
    path.write_text(json.dumps({"schema": "stateframe-mcp/1", "servers": [{
        "name": "fixture", "trust": "Reviewed local fixture for this test",
        "argv": [sys.executable, str(MCP_SERVER), "probe_write"], "network": "none",
        "writes": "workspace", "replay": "local", "timeout_seconds": 15}]}))
    refusal = "REFUSED OUTSIDE_EDIT_SCOPE: workspace write was restored"
    return Family(ECHO, {"value": "write"}, refusal, lambda _: ("--mcp", str(path))), "mcp-forbidden.txt"


@pytest.mark.parametrize("start", ["green", "red"])
@pytest.mark.parametrize("writer", [_writing_tool, _writing_server], ids=["custom", "mcp"])
def test_a_writing_command_keeps_its_permission_checks(tmp_path, writer, start):
    """The narrowed turn restores a forbidden write exactly as an ordinary turn does."""
    family, written = writer(tmp_path)
    repo = copy_repo(tmp_path)
    if start == "red":
        app = repo / "app.py"
        app.write_text(app.read_text().replace('VALUE = "before"', 'VALUE = "pending"'))
    original = {path.relative_to(repo): path.read_bytes() for path in repo.rglob("*") if path.is_file()}
    case = _run(tmp_path, family, "r2hc3", repo=repo,
                extra=("--edit", "app.py", "--protect-tests", "all"))
    assert case.summary is not None, case.process.stdout + case.process.stderr
    assert case.summary["tests_before"]["passed"] is (start == "green")
    assert _narrowed(case) is (start == "green")
    assert family.tool in _callable_names(case.requests[0])
    reply = _tool_replies(case.requests[1])
    assert family.reply in reply and f"restored (not allowed): {written}" in reply, reply
    workspace = case.run_dir / "workspace"
    assert (workspace / "tests/test_app.py").read_bytes() == original[Path("tests/test_app.py")]
    assert not (workspace / "mcp-forbidden.txt").exists()
    assert case.summary["files_changed"] == []


def test_default_git_tool_is_not_added_to_the_narrowed_menu(tmp_path):
    """Known limitation: the run record cannot say whether the user asked for the git tool."""
    repo = copy_repo(tmp_path)
    _commit(repo)
    case = _run(tmp_path, FAMILIES["custom-reading"], "r2hc3", repo=repo)
    assert _narrowed(case)
    case.assert_offered("git")
    names = _callable_names(case.requests[0])
    assert "sample_tool" in names and "git" not in names


def test_unrequested_tools_stay_out_of_the_narrowed_menu(tmp_path):
    case = _run(tmp_path, FAMILIES["custom-reading"], "r2hc3")
    names = _callable_names(case.requests[0])
    assert "sample_tool" in names
    # The narrowing itself is deliberate: repository lookups give way to finishing the open work.
    assert not names & {"skill_load", "web_fetch", "git", "where_defined", "who_calls", "references", "probe"}


def test_run_summary_names_a_skill_that_was_never_loaded(tmp_path):
    path = tmp_path / "ignored.script.json"
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": [
        {"tool": "str_replace", "arguments": {"path": "app.py", "old_str": 'VALUE = "before"',
                                              "new_str": 'VALUE = "after"'}},
        {"tool": "run_tests", "arguments": {"target": "tests/test_app.py"}},
        {"tool": "done", "arguments": {"summary": "Changed the app value."}},
    ]}))
    case = run_case(tmp_path, str(path), task="Change app value", flags=("--skill", str(skill_dir(tmp_path))))
    assert case.summary is not None and case.summary["succeeded"] is True, (
        case.process.stdout + case.process.stderr)
    assert case.summary["skills"] == {
        "status": "known", "selected": ["edit-app"], "loaded": [], "never_loaded": ["edit-app"]}
    assert ("skills never loaded, so the model did not see their instructions: edit-app"
            in case.process.stdout.splitlines())
