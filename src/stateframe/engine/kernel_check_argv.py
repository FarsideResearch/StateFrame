"""Bound check argv to the execution policy without changing what runs.

Under the bound the argv is returned unchanged (byte-identical). Over it, a pytest
selection moves into an ``@args`` file under ``.stateframe/`` (excluded from every
workcopy walk, so never diffed or hashed); anything else fails closed.
"""
from __future__ import annotations

import hashlib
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


def fits(argv: Sequence[str]) -> bool:
    return len(argv) <= MAX_ARGV_ITEMS and sum(len(a) for a in argv) <= MAX_ARGV_BYTES


def is_pytest(prefix: Sequence[str]) -> bool:
    """True when prefix invokes pytest (``pytest`` or ``<python> -m pytest``)."""
    items = list(prefix)
    if any(Path(a).name in {"pytest", "py.test"} for a in items[:1]):
        return True
    return any(items[i] == "-m" and items[i + 1] == "pytest" for i in range(len(items) - 1))


def bounded_argv(prefix: Sequence[str], targets: Sequence[str], workdir: Path | str) -> BoundedArgv:
    """Return prefix+targets, or prefix+['@<argfile>'] for an over-bound pytest selection.

    The argfile path is relative to ``workdir`` (the check's cwd), content-addressed,
    one target per line, so reruns are deterministic and idempotent.
    """
    prefix, targets = [str(p) for p in prefix], [str(t) for t in targets]
    full = prefix + targets
    if fits(full):
        return BoundedArgv(full, "direct", len(targets))
    if not is_pytest(prefix):
        raise unbounded_error(full)
    if any("\n" in t or "\r" in t for t in targets):
        raise CheckArgvUnbounded("check target contains a newline; cannot write an args file")
    body = "".join(t + "\n" for t in targets)
    name = hashlib.sha256(body.encode()).hexdigest()[:16] + ".args"
    rel = ARGFILE_DIR / name
    path = Path(workdir) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != body:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(body)
        tmp.replace(path)
    argv = prefix + ["@" + rel.as_posix()]
    if not fits(argv):
        raise unbounded_error(argv)
    return BoundedArgv(argv, "argfile", len(targets), rel.as_posix())


def unbounded_error(argv: Sequence[str]) -> CheckArgvUnbounded:
    n, size = len(argv), sum(len(a) for a in argv)
    return CheckArgvUnbounded(
        f"check command has {n} args / {size} bytes, bound {MAX_ARGV_ITEMS} args / {MAX_ARGV_BYTES} bytes: "
        "pass a directory or a shorter --test-cmd")
