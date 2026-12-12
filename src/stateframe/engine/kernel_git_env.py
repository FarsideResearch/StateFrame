"""Environment for git children: inherited GIT_* variables never steer our git calls.

`git bisect run` (and other wrappers) export GIT_DIR and friends. A git child that inherits them
ignores its `-C <dir>` / cwd and reads or writes the ENCLOSING repository instead; an enginecheck
fixture once committed into a crew clone and set core.bare=true there. Every git spawn builds its
environ with scrubbed_git_env: the inherited environ minus every GIT_* key except commit identity,
then the call site's own deliberate keys (a private GIT_DIR, GIT_CONFIG_NOSYSTEM, ...) on top.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

# Commit identity is the only GIT_* input a caller may intentionally pass through the environ.
IDENTITY_KEYS = frozenset({
    "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_AUTHOR_DATE",
    "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "GIT_COMMITTER_DATE",
})


def scrubbed_git_env(base: Mapping[str, str] | None = None,
                     overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a new environ: `base` (default os.environ) without inherited GIT_* keys, plus `overrides`.

    The input is never mutated. Overrides are applied after the scrub, so a site's explicit GIT_*
    settings survive.
    """
    source = os.environ if base is None else base
    result = {str(key): str(value) for key, value in source.items()
              if not str(key).startswith("GIT_") or str(key) in IDENTITY_KEYS}
    if overrides:
        result.update({str(key): str(value) for key, value in overrides.items()})
    return result
