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


def test_caches_mount_read_only_on_bwrap_only(tmp_path: Path) -> None:
    from kernel_sandbox_env import readonly_cache_dirs, with_readonly_caches

    (tmp_path / ".cache" / "tree-sitter").mkdir(parents=True)
    caches = readonly_cache_dirs({"HOME": str(tmp_path)})
    path = str((tmp_path / ".cache" / "tree-sitter").resolve())
    assert caches == {"TREE_SITTER_DIR": path}
    # An absolute bwrap path (as the backend resolves it); never executed here.
    bwrap = str(tmp_path / "bin" / "bwrap")
    assert with_readonly_caches([bwrap, "--unshare-all", "py"], caches) == [
        bwrap, "--ro-bind", path, path, "--setenv", "TREE_SITTER_DIR", path, "--unshare-all", "py"]
    assert with_readonly_caches(["sandbox-exec", "-p", "x", "py"], caches) == ["sandbox-exec", "-p", "x", "py"]
    # After the private /tmp, so caches under /tmp (tmp_path on many hosts) stay visible.
    assert with_readonly_caches(["bwrap", "--tmpfs", "/tmp", "--ro-bind", "/w", "/w", "py"], caches) == [
        "bwrap", "--tmpfs", "/tmp", "--ro-bind", path, path, "--setenv", "TREE_SITTER_DIR", path,
        "--ro-bind", "/w", "/w", "py"]


def test_caches_under_tmp_are_kept(tmp_path: Path) -> None:
    from kernel_sandbox_env import readonly_cache_dirs

    cache = Path("/tmp") / f"sbx-cache-{tmp_path.name}"
    cache.mkdir(exist_ok=True)
    try:
        assert readonly_cache_dirs({"HOME": "/nonexistent", "PIP_CACHE_DIR": str(cache)}) == {
            "PIP_CACHE_DIR": str(cache.resolve())}
    finally:
        cache.rmdir()
