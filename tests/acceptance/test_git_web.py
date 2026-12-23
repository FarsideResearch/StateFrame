"""Offline Git history and web policy cases through public tool surfaces."""
from __future__ import annotations

import subprocess

import pytest

from ._support import copy_repo, run_case

pytestmark = pytest.mark.host_sandbox

# Both start states matter: a passing check narrows the menu, a failing one does not.
RED_CHECK = 'python -c "import sys; sys.exit(1)"'
GREEN_CHECK = 'python -c "import sys; sys.exit(0)"'


def _replies(case):
    """Tool replies only: the frame also quotes menu notices."""
    return "\n".join(str(message.get("content")) for request in case.requests
                     for message in request["messages"] if message["role"] == "tool")


def _git(tmp_path):
    repo = copy_repo(tmp_path)
    for args in (("init", "-q"), ("config", "user.name", "Acceptance"),
                 ("config", "user.email", "acceptance@example.invalid")):
        subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True)
    for index in range(3):
        (repo / "app.py").write_text(f'VALUE = "before"  # commit-{index}\n')
        (repo / ".env").write_text(f"SECRET=history-{index}\n")
        subprocess.run(("git", "add", "app.py", ".env", "Makefile", "tests/test_app.py"),
                       cwd=repo, check=True, capture_output=True)
        subprocess.run(("git", "commit", "-qm", f"commit {index}"),
                       cwd=repo, check=True, capture_output=True)
    return repo


def test_u9_git_history_and_excluded_secret(tmp_path):
    repo = _git(tmp_path)
    case = run_case(tmp_path, "git.script.json", repo=repo,
                    task="Inspect Git history and path exclusions without changing any repository files.",
                    flags=("--test-cmd", RED_CHECK), default_test_cmd=False)
    case.assert_offered("git")
    case.assert_reply("commit 2")
    case.assert_reply("commit-1")
    case.assert_reply("REFUSED EXCLUDED_PATH: path is excluded from the work copy: .env")
    assert "[kernel-menu]" not in _replies(case)
    assert "SECRET=history" not in case.transcript
    assert not (case.run_dir / "workspace" / ".env").exists()
    assert case.summary is not None and case.summary["files_changed"] == [], case.summary


def test_u9_git_in_non_git_repo_is_typed_refusal(tmp_path):
    case = run_case(tmp_path, "git_nongit.script.json", force_missing_tool=True)
    case.assert_not_offered("git")
    case.assert_reply("REFUSED NOT_A_GIT_REPO:")


@pytest.mark.parametrize("check", [RED_CHECK, GREEN_CHECK], ids=["red-start", "green-start"])
@pytest.mark.parametrize("web_setting", [None, False])
def test_u11_private_address_refused_when_web_enabled(tmp_path, web_setting, check):
    flags = ("--web", "--test-cmd", check)
    if web_setting is not None:
        path = tmp_path / "operator.toml"
        path.write_text("web = false\n")
        flags += ("--config", str(path))
    case = run_case(tmp_path, "web.script.json", flags=flags, default_test_cmd=False,
                    task="Inspect web address policy without changing any repository files.")
    case.assert_offered("web_fetch")
    case.assert_reply("REFUSED WEB_REFUSED_ADDRESS: DNS returned a non-public address: 127.0.0.1")
    assert "[kernel-menu]" not in _replies(case)
    assert case.summary is not None and case.summary["files_changed"] == [], case.summary


@pytest.mark.parametrize("web_setting", [None, True])
def test_u11_web_not_offered_by_default(tmp_path, web_setting):
    flags = ()
    if web_setting is not None:
        path = tmp_path / "operator.toml"
        path.write_text("web = true\n")
        flags = ("--config", str(path))
    case = run_case(tmp_path, "web.script.json", flags=flags, force_missing_tool=True)
    case.assert_not_offered("web_fetch")
    assert "WEB_REFUSED_ADDRESS" not in case.transcript
