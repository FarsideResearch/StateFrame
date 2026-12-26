"""Task file scope stays intact through parallel projection and host delivery."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import sys
from types import SimpleNamespace

import pytest

from _stateframe_home import isolated_stateframe_home
from barrier_endpoint import BarrierEndpoint
from stateframe import cli, runner
from engine_run import run_monitored
from stateframe.scripted_endpoint import Script, serve
from tools.compare_mutation_off_requests import write_launcher
from tools.feature_removed import ROOT, tree_without
from tools.pinned_tree import pinned_tree


pytestmark = pytest.mark.host_sandbox


def _repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "target.py").write_text(
        "def target_value():\n    return 1\n", encoding="utf-8")
    (repo / "pkg" / "quiet.py").write_text("VALUE = 0\n", encoding="utf-8")
    (repo / "tests" / "test_target.py").write_text(
        "from pkg.target import target_value\n\n"
        "def test_target_value():\n    assert target_value() == 2\n", encoding="utf-8")
    (repo / "tests" / "test_quiet.py").write_text(
        "from pkg.quiet import VALUE\n\n"
        "def test_quiet_value():\n    assert VALUE == 0\n", encoding="utf-8")
    return repo


def _snapshot(repo: Path) -> dict[str, bytes]:
    return {path.relative_to(repo).as_posix(): path.read_bytes()
            for path in repo.rglob("*") if path.is_file()}


def _pin_run_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "secrets", SimpleNamespace(
        token_hex=lambda size: "0123456789abcdef" * 2 if size == 16 else secrets.token_hex(size)))


def test_scoped_parallel_cli_submits_only_the_target(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    before = _snapshot(repo)
    run_dir = tmp_path / "run"
    units = [
        {"id": "target", "goal": "Make target_value return 2.",
         "owns": ["pkg/target.py"], "creates": [], "exports": [], "consumes": [],
         "reads": [], "requirements": [], "check": {"tests": ["tests/test_target.py"]}},
        {"id": "quiet", "goal": "Leave the quiet module unchanged.",
         "owns": ["pkg/quiet.py"], "creates": [], "exports": [], "consumes": [],
         "reads": [], "requirements": [], "check": {"tests": ["tests/test_quiet.py"]}},
    ]
    parent = [
        {"tool": "parallel", "arguments": {"subframes": units}},
        {"tool": "done", "arguments": {"summary": "Updated target_value."}},
    ]
    subframes = {
        "target": [{"tool": "str_replace", "arguments": {
            "path": "pkg/target.py", "old_str": "return 1", "new_str": "return 2"}}],
        "quiet": [{"tool": "done", "arguments": {"summary": "No change needed."}}],
    }

    for name in tuple(os.environ):
        if name.startswith("STATEFRAME_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STATEFRAME_HOME", str(tmp_path / "stateframe-home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _pin_run_identity(monkeypatch)

    with BarrierEndpoint(parent, subframes, slots=2) as endpoint:
        exit_code = cli.main([
            "run", "--repo", str(repo), "--task",
            "Fix pkg/target.py to return 2. Only edit pkg/target.py and pkg/quiet.py.",
            "--endpoint", endpoint.url, "--model", "scripted", "--profile", "r2hc3",
            "--run-dir", str(run_dir), "--max-turns", "20", "--parallel", "2",
            "--python", sys.executable, "--test-python", sys.executable, "--shell", "off",
            "--target", "pkg/target.py", "--edit", "pkg/quiet.py", "--check", "tests/test_target.py",
            "--protect-tests", "off", "--in-place", "--quiet", "--json",
        ])
        assert exit_code == 0, capsys.readouterr().out
        endpoint.assert_consumed()

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    after = _snapshot(repo)
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))

    assert spec["public_row"]["task_file_scope"] == ["pkg/target.py", "pkg/quiet.py"]
    assert summary["engine_result"] == "SUBMITTED"
    assert summary["candidate_files_written"] == ["pkg/target.py"]
    assert changed == ["pkg/target.py"]
    assert (repo / "pkg" / "target.py").read_text(encoding="utf-8") == (
        "def target_value():\n    return 2\n")


# Every run looks for a scope, so the copy keeps that call and never finds one.
NO_TASK_SCOPE = {"task_row.py": {"_parse_task_scope": "_ParsedTaskScope(None)"}}


@pytest.mark.parametrize("scoped", [False, True], ids=["unscoped", "scoped-control"])
def test_unscoped_cli_request_bytes_match_tree_with_scopes_disabled(
        tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, scoped: bool,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare complete request bytes with and without task scope parsing."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("A small unscoped task input.\n", encoding="utf-8")
    (repo / "notes.md").write_text("Notes.\n", encoding="utf-8")
    removed = tree_without({}, tmp_path / "without-scopes", returning=NO_TASK_SCOPE)
    launcher = tmp_path / "launch.py"
    write_launcher(launcher)
    task = "Inspect README.md and report its contents" + (" in notes.md. Only edit notes.md." if scoped else ".")
    requests, rows = [], []
    arms = [("current", ROOT), ("removed", removed)]
    if not scoped:
        arms.append(("published", pinned_tree("bb944536076c2210b108eb1d6f94516d48f08ff4", tmp_path_factory)))
    for name, tree in arms:
        script = Script({"steps": [
            {"tool": "read", "arguments": {"path": "README.md"}},
            *([{"tool": "str_replace", "arguments": {
                "path": "notes.md", "old_str": "Notes.", "new_str": "A small task input."}}] if scoped else []),
            {"tool": "done", "arguments": {"summary": "Read the task input."}},
        ]})
        server = serve(script)
        run_dir = tmp_path / "run"
        home = tmp_path / f"{name}-home"
        home.mkdir()
        # Give each comparison its own cache, even when the test session already has one.
        monkeypatch.setenv("STATEFRAME_HOME", str(home / "stateframe"))
        environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
        environment.update(HOME=str(home), STATEFRAME_HOME=isolated_stateframe_home(), PYTHONHASHSEED="0",
                           PYTHONPATH=str(tree / "src"), PYTHONDONTWRITEBYTECODE="1")
        try:
            result = run_monitored([
                sys.executable, str(launcher), "run", "--repo", str(repo), "--task", task,
                "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                "--profile", "r2hc3", "--run-dir", str(run_dir), "--max-turns", "4", "--parallel", "off",
                "--python", sys.executable, "--test-python", sys.executable, "--shell", "off",
                "--check-cmd", f"{sys.executable} -c pass", "--quiet", "--json",
            ], env=environment, run_dir=run_dir, expected_seconds=240, capture_output=True, text=True,
                step=f"{name} task scope run")
        finally:
            server.shutdown()
            server.server_close()
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        requests.append([path.read_bytes() for path in sorted((run_dir / "wire").glob("*.request.json"))])
        rows.append(json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))["public_row"])
        run_dir.rename(tmp_path / f"{name}-run")

    expected_sends = 3 if scoped else 2
    assert all(len(arm_requests) == expected_sends for arm_requests in requests)
    assert "task_file_scope" not in rows[1]
    if scoped:
        # The control: a task that names its files must behave differently without the feature.
        assert rows[0]["task_file_scope"] == ["notes.md"]
        assert rows[0] != rows[1]
    else:
        assert rows[0] == rows[1] == rows[2]
        assert requests[0] == requests[1] == requests[2]
