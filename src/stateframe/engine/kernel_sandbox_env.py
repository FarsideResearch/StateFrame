"""Allowlisted environment for engine-launched runs of workspace code.

Workspace code (conftest.py, test modules, imported product modules) must never see provider
keys or ambient credentials from the engine process. Everything not named here is dropped,
so a new secret variable is excluded by default rather than by pattern.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

if __package__:
    from .kernel_safe_paths import safe_expanduser, safe_home
else:
    from kernel_safe_paths import safe_expanduser, safe_home

# Exact names kept from the base environment.
_ALLOWED = frozenset({"PATH", "LANG", "LANGUAGE", "TZ", "TERM", "PYTHONHASHSEED",
                      "PYTHONDONTWRITEBYTECODE", "PYTHONIOENCODING", "PYTHONUTF8",
                      "PYTEST_DISABLE_PLUGIN_AUTOLOAD"})
# Locale variables (LC_ALL, LC_CTYPE, ...).
_ALLOWED_PREFIXES = ("LC_",)
# Never kept, even when a caller asks: these redirect the interpreter to other code or
# carry credentials whatever the caller believes.
_CREDENTIAL_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH",
                       "SESSION", "COOKIE")
_CREDENTIAL_PREFIXES = ("AWS_", "AZURE_", "GOOGLE_", "GCP_", "GH_", "GITHUB_", "SSH_")


def is_credential_name(name: str) -> bool:
    """True when `name` looks like it carries a credential (fail-closed heuristic)."""
    upper = name.upper()
    return upper.startswith(_CREDENTIAL_PREFIXES) or any(marker in upper for marker in _CREDENTIAL_MARKERS)


def scrubbed_env(base: Mapping[str, str], *, keep: Iterable[str] = (),
                 home: str | None = None, tmpdir: str | None = None) -> dict[str, str]:
    """Allowlisted copy of `base`.

    `keep` admits extra exact names (host-declared task variables), but never a name that
    looks like a credential. `home`/`tmpdir` replace HOME and TMPDIR (dropped otherwise).
    """
    extra = {name for name in keep if not is_credential_name(name)}
    clean = {name: value for name, value in base.items()
             if (name in _ALLOWED or name.startswith(_ALLOWED_PREFIXES) or name in extra)
             and not is_credential_name(name)}
    if home is not None:
        clean["HOME"] = home
    if tmpdir is not None:
        clean["TMPDIR"] = tmpdir
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    return clean


# Tool caches tests may legitimately read (parsers, packages, models). Mounted read-only at
# their real paths; the variable is pointed at that path so a HOME-relative default still
# resolves after HOME moves to the sandbox scratch dir. Never the whole ~/.cache.
_CACHE_VARS: tuple[tuple[str, str], ...] = (
    ("TREE_SITTER_DIR", ".cache/tree-sitter"),
    ("PIP_CACHE_DIR", ".cache/pip"),
    ("UV_CACHE_DIR", ".cache/uv"),
    ("HF_HOME", ".cache/huggingface"),
)


def readonly_cache_dirs(base: Mapping[str, str]) -> dict[str, str]:
    """Existing tool cache dirs as {VAR: absolute path}; credential-free by construction."""
    home = base.get("HOME") or safe_home()
    found: dict[str, str] = {}
    for name, default in _CACHE_VARS:
        raw = base.get(name) or (str(Path(home) / default) if home else "")
        if not raw:
            continue
        try:
            path = safe_expanduser(raw)
        except RuntimeError:  # "~" path with no resolvable home: nothing to mount
            continue
        if path.is_absolute() and path.is_dir():
            found[name] = str(path.resolve())
    return found


def with_readonly_caches(command: list[str], caches: Mapping[str, str]) -> list[str]:
    """Add read-only cache mounts + variables to a bwrap argv; other backends unchanged."""
    if not command or Path(command[0]).name != "bwrap" or not caches:
        return command
    extra: list[str] = []
    for name, path in sorted(caches.items()):
        extra += ["--ro-bind", path, path, "--setenv", name, path]
    # Mount after bwrap's private /tmp tmpfs, or a cache under /tmp would be hidden by it.
    at = 1
    for index in range(1, len(command) - 1):
        if command[index] == "--tmpfs" and command[index + 1] == "/tmp":
            at = index + 2
            break
    return [*command[:at], *extra, *command[at:]]


def sandboxed_workspace_command(argv: list[str], root: Path, base: Mapping[str, str], *,
                                selected_python: str) -> tuple[list[str], dict[str, str]]:
    """argv wrapped in the read-only workspace sandbox with the allowlisted environment.

    Raises OSError when no sandbox can start: callers skip the check, never run bare.
    """
    if __package__:
        from .kernel_execution_policy import _host_task_env_keys
        from .kernel_test_isolation import isolated_command
    else:
        from kernel_execution_policy import _host_task_env_keys
        from kernel_test_isolation import isolated_command
    if not os.access(selected_python, os.X_OK):
        raise FileNotFoundError(selected_python)
    environment = scrubbed_env(base, keep=_host_task_env_keys())
    try:
        command, sandbox_env = isolated_command(list(argv), root, environment,
                                                readonly_workspace=True, selected_python=selected_python)
    except RuntimeError as error:
        raise OSError(str(error)) from error
    return with_readonly_caches(command, readonly_cache_dirs(base)), sandbox_env


__all__ = ["is_credential_name", "readonly_cache_dirs", "sandboxed_workspace_command", "scrubbed_env",
           "with_readonly_caches"]
