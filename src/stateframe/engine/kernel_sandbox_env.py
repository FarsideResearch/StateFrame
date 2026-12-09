"""Allowlisted environment for engine-launched runs of workspace code.

Workspace code (conftest.py, test modules, imported product modules) must never see provider
keys or ambient credentials from the engine process. Everything not named here is dropped,
so a new secret variable is excluded by default rather than by pattern.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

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


__all__ = ["is_credential_name", "scrubbed_env"]
