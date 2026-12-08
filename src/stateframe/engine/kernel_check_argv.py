"""Bound check argv to the execution policy without changing what runs.

Under the bound the argv is returned unchanged (byte-identical). Over it, a pytest
selection moves into an ``@args`` file under ``.stateframe/`` (excluded from every
workcopy walk, so never diffed or hashed); anything else fails closed.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from kernel_execution_policy import MAX_ARGV_BYTES, MAX_ARGV_ITEMS

ARGFILE_DIR = Path(".stateframe") / "check-args"


class CheckArgvUnbounded(ValueError):
    """A check command cannot be expressed within the policy argv bound."""


@dataclass(frozen=True)
class BoundedArgv:
    argv: list[str]
    mode: str  # "direct" | "argfile"
    targets: int
    argfile: str | None = None
    argfile_sha256: str | None = None


def fits(argv: Sequence[str]) -> bool:
    return len(argv) <= MAX_ARGV_ITEMS and sum(len(a) for a in argv) <= MAX_ARGV_BYTES


def is_pytest(prefix: Sequence[str]) -> bool:
    """True when prefix invokes pytest (``pytest`` or ``<python> -m pytest``)."""
    items = list(prefix)
    if any(Path(a).name in {"pytest", "py.test"} for a in items[:1]):
        return True
    return any(items[i] == "-m" and items[i + 1] == "pytest" for i in range(len(items) - 1))


def bounded_argv(prefix: Sequence[str], targets: Sequence[str], workdir: Path | str, *,
                 force: bool = False) -> BoundedArgv:
    """Return prefix+targets, or prefix+['@<argfile>'] for an over-bound pytest selection.

    The argfile path is relative to ``workdir`` (the check's cwd), content-addressed,
    one target per line, so reruns are deterministic and idempotent. ``force`` selects the
    args file even when the bare command fits (a wrapper around it is what overflows).
    """
    prefix, targets = [str(p) for p in prefix], [str(t) for t in targets]
    full = prefix + targets
    if fits(full) and not force:
        return BoundedArgv(full, "direct", len(targets))
    if not is_pytest(prefix):
        raise unbounded_error(full)
    root = Path(workdir).resolve()
    for target in targets:
        _check_target(target, root)
    body = "".join(t + "\n" for t in targets)
    digest = hashlib.sha256(body.encode()).hexdigest()
    rel = ARGFILE_DIR / (digest[:16] + ".args")
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    # Host-written on every check, never reused: whatever sits at this path
    # (possibly planted by the model) is replaced atomically, then made read-only.
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(body)
    os.chmod(tmp, 0o444)
    tmp.replace(path)
    argv = prefix + ["@" + rel.as_posix()]
    if not fits(argv):
        raise unbounded_error(argv)
    return BoundedArgv(argv, "argfile", len(targets), rel.as_posix(), digest)


def _check_target(target: str, root: Path) -> None:
    """An argfile line must be an existing path / node id inside the workspace, never an option."""
    if not target or target != target.strip() or any(c in target for c in "\n\r\x00"):
        raise CheckArgvUnbounded(f"check target {target!r} is not a plain path")
    if target.startswith(("-", "@")):
        raise CheckArgvUnbounded(f"check target {target!r} looks like an option; refusing to write it to an args file")
    file_part = target.split("::", 1)[0]
    candidate = Path(file_part)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise CheckArgvUnbounded(f"check target {target!r} is outside the workspace")
    if not resolved.exists():
        raise CheckArgvUnbounded(f"check target {target!r} does not exist in the workspace")


def unbounded_error(argv: Sequence[str]) -> CheckArgvUnbounded:
    n, size = len(argv), sum(len(a) for a in argv)
    return CheckArgvUnbounded(
        f"check command has {n} args / {size} bytes, bound {MAX_ARGV_ITEMS} args / {MAX_ARGV_BYTES} bytes: "
        "pass a directory or a shorter --test-cmd")
