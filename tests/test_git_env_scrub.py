"""Inherited GIT_* variables (for example from `git bisect run`) must never steer our git children.

An inherited GIT_DIR made the enginecheck scenario fixture commit into the enclosing repo and
flip core.bare there. Every git spawn now goes through kernel_git_env.scrubbed_git_env.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from kernel_git_env import IDENTITY_KEYS, scrubbed_git_env

_CLEAN = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _git(repo: Path, *args: str) -> str:
    env = {**_CLEAN, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    return subprocess.run(["git", "-C", str(repo), *args], env=env, capture_output=True,
                           text=True, check=True).stdout


def _decoy(path: Path) -> Path:
    path.mkdir()
    (path / "decoy.txt").write_text(f"decoy {path.name}\n")
    _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "-c", "user.name=Decoy", "-c", "user.email=decoy@example.invalid",
         "commit", "-q", "-m", f"decoy root {path.name}")
    return path


def _snapshot(repo: Path) -> dict[str, tuple[bytes, int]]:
    root = repo / ".git"
    return {str(item.relative_to(root)): (item.read_bytes(), item.stat().st_mtime_ns)
            for item in sorted(root.rglob("*")) if item.is_file()}


def test_scrub_removes_inherited_git_location_and_config_vars():
    names = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
             "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_CEILING_DIRECTORIES",
             "GIT_NAMESPACE", "GIT_PREFIX", "GIT_CONFIG", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_COUNT",
             "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0", "GIT_CONFIG_PARAMETERS", "GIT_EXEC_PATH",
             "GIT_SSH_COMMAND", "GIT_TRACE")
    base = {name: "/somewhere" for name in names}
    assert scrubbed_git_env(base) == {}


def test_scrub_keeps_identity_and_non_git_vars_and_does_not_mutate_input():
    base = {key: f"value-{key}" for key in IDENTITY_KEYS}
    base.update({"PATH": "/usr/bin", "HOME": "/home/x", "GIT_DIR": "/enclosing/.git",
                 "MY_GIT_DIR": "kept", "git_dir": "kept-lowercase"})
    before = dict(base)
    result = scrubbed_git_env(base)
    assert base == before
    assert result is not base
    assert "GIT_DIR" not in result
    assert {key: result[key] for key in IDENTITY_KEYS} == {key: before[key] for key in IDENTITY_KEYS}
    assert result["PATH"] == "/usr/bin" and result["MY_GIT_DIR"] == "kept"
    assert result["git_dir"] == "kept-lowercase"
    assert set(IDENTITY_KEYS) == {"GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_AUTHOR_DATE",
                                  "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "GIT_COMMITTER_DATE"}


def test_explicit_site_keys_survive_the_scrub(monkeypatch):
    monkeypatch.setenv("GIT_DIR", "/enclosing/.git")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "1")
    result = scrubbed_git_env(overrides={"GIT_DIR": "/private/store", "GIT_TERMINAL_PROMPT": "0"})
    assert result["GIT_DIR"] == "/private/store"
    assert result["GIT_TERMINAL_PROMPT"] == "0"
    assert result["PATH"] == os.environ["PATH"]


def test_default_base_is_the_live_environ(monkeypatch):
    monkeypatch.setenv("GIT_WORK_TREE", "/enclosing")
    monkeypatch.setenv("SF_PROBE_KEEP", "yes")
    result = scrubbed_git_env()
    assert "GIT_WORK_TREE" not in result and result["SF_PROBE_KEEP"] == "yes"
    assert os.environ["GIT_WORK_TREE"] == "/enclosing"


def test_enginecheck_scenario_never_writes_into_an_enclosing_repo(tmp_path, monkeypatch):
    from enginecheck import Scenario, run

    enclosing = _decoy(tmp_path / "enclosing")
    head = _git(enclosing, "rev-parse", "HEAD").strip()
    before = _snapshot(enclosing)
    monkeypatch.setenv("GIT_DIR", str(enclosing / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(enclosing))
    monkeypatch.setenv("GIT_INDEX_FILE", str(enclosing / ".git" / "index"))
    trace = run(Scenario(
        files={"sample.py": b"value = 1\n"},
        task="Read sample.py.",
        steps=[{"tool": "read", "arguments": {"path": "sample.py"}}],
        switches={"STATEFRAME_PROMPT_CACHE_UNPINNED": "on", "STATEFRAME_VISIBLE_REFRESH": "off"},
        cli_args=("--parallel", "off"), max_turns=1,
    ), tmp_path / "run")
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    monkeypatch.delenv("GIT_INDEX_FILE")
    assert _snapshot(enclosing) == before
    assert _git(enclosing, "config", "--get", "core.bare").strip() == "false"
    assert _git(enclosing, "rev-parse", "HEAD").strip() == head
    assert _git(enclosing, "rev-list", "--count", "--all").strip() == "1"
    # The scenario itself still ran: it read the file from its own fresh repo.
    assert any(event["kind"] == "working_set_submission" for event in trace.events)
    assert any("value = 1" in str(wire) for wire in trace.request_json)


def test_mutation_project_id_ignores_an_inherited_git_dir(tmp_path, monkeypatch):
    from kernel_mutate_store import project_id

    repo = _decoy(tmp_path / "repo")
    decoy = _decoy(tmp_path / "decoy")
    expected = project_id(repo)
    before = _snapshot(decoy)
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    assert project_id(repo) == expected
    monkeypatch.delenv("GIT_DIR")
    assert _snapshot(decoy) == before
