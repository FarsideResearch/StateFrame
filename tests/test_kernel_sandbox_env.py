from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "stateframe" / "engine"))

from kernel_sandbox_env import is_credential_name, scrubbed_env  # noqa: E402

BASE = {
    "PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C", "HOME": "/home/u", "TMPDIR": "/tmp",
    "DEEPINFRA_API_KEY": "k", "OPENAI_API_KEY": "k", "GITHUB_TOKEN": "t", "AWS_PROFILE": "p",
    "AWS_SECRET_ACCESS_KEY": "s", "SSH_AUTH_SOCK": "/s", "PYTHONPATH": "/evil", "PYTHONSTARTUP": "/x",
    "DATABASE_URL": "postgres://", "MY_PASSWORD": "x",
}


def test_allowlist_drops_everything_unlisted() -> None:
    assert scrubbed_env(BASE) == {"PATH": "/usr/bin", "LANG": "C.UTF-8", "LC_ALL": "C",
                                  "PYTHONDONTWRITEBYTECODE": "1"}


def test_keep_admits_host_names_but_never_credentials() -> None:
    env = scrubbed_env(BASE, keep=["DATABASE_URL", "DEEPINFRA_API_KEY", "GITHUB_TOKEN", "AWS_PROFILE"])
    assert env["DATABASE_URL"] == "postgres://"
    assert not {"DEEPINFRA_API_KEY", "GITHUB_TOKEN", "AWS_PROFILE"} & set(env)


def test_home_and_tmpdir_are_replaced() -> None:
    env = scrubbed_env(BASE, home="/w/.test-tmp", tmpdir="/w/.test-tmp")
    assert env["HOME"] == env["TMPDIR"] == "/w/.test-tmp"


def test_credential_names() -> None:
    for name in ("X_API_KEY", "api_token", "AWS_REGION", "CLIENT_SECRET", "SSH_AUTH_SOCK"):
        assert is_credential_name(name)
    for name in ("PATH", "LANG", "DATABASE_URL"):
        assert not is_credential_name(name)
