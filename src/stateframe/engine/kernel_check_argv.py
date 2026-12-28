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
from tempfile import mkdtemp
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
                 force: bool = False, private_argfile: bool = False) -> BoundedArgv:
    """Return prefix+targets, or prefix+['@<argfile>'] for an over-bound pytest selection.

    The argfile path is relative to ``workdir`` (the check's cwd), content-addressed,
    one target per line, so reruns are deterministic and idempotent. ``force`` selects the
    args file even when the bare command fits (a wrapper around it is what overflows).
    A caller that owns a temporary workdir can use ``private_argfile`` to bypass
    the workdir's ordinary spool and place the file in a fresh private directory.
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
    if private_argfile:
        directory = Path(mkdtemp(prefix=".stateframe-parent-args-", dir=root))
        path = directory / "selection.args"
        with path.open("x", encoding="utf-8") as handle:
            handle.write(body)
        path.chmod(0o444)
        rel = path.relative_to(root)
    else:
        rel = ARGFILE_DIR / (digest[:16] + ".args")
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        # Host-written on every check, never reused: make each replacement read-only.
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


# pytest options that consume the next token as their value; that token is never a target.
PYTEST_VALUE_OPTIONS = frozenset({
    "-k", "-m", "-p", "-c", "-o", "-W", "-r", "-n", "--rootdir", "--confcutdir", "--ignore", "--ignore-glob",
    "--deselect", "--maxfail", "--basetemp", "--junitxml", "--import-mode", "--durations", "--tb", "--color",
    "--override-ini", "--cache-dir", "--log-level", "--log-file", "--capture", "--dist", "--numprocesses",
    "--config-file", "--timeout", "--cov", "--cov-report", "--cov-config"})


def split_selection(argv: Sequence[str], workdir: Path | str) -> tuple[list[str], list[str]]:
    """Split a pytest argv into (prefix, selection): the trailing run of existing workspace targets.

    A token right after a value-taking option is that option's value and stays in the prefix, as
    does everything up to and including the pytest launcher itself. Options never move; with
    trailing options the selection is empty and the caller fails closed.
    """
    items = [str(a) for a in argv]
    root = Path(workdir)
    launcher = next((i + 1 for i, a in enumerate(items) if Path(a).name in {"pytest", "py.test"}), None)
    marker = next((i + 2 for i, a in enumerate(items) if a == "-m" and items[i + 1:i + 2] == ["pytest"]), None)
    # Callers that pass only the argument tail (no launcher) get floor 0; they checked pytest already.
    floor = min((x for x in (launcher, marker) if x is not None), default=0)
    start = len(items)
    while start > floor:
        item = items[start - 1]
        if (not item or item.startswith(("-", "@")) or (start >= 2 and items[start - 2] in PYTEST_VALUE_OPTIONS)
                or not (root / item.split("::", 1)[0]).exists()):
            break
        start -= 1
    return items[:start], items[start:]


def unbounded_error(argv: Sequence[str]) -> CheckArgvUnbounded:
    n, size = len(argv), sum(len(a) for a in argv)
    return CheckArgvUnbounded(
        f"check command has {n} args / {size} bytes, bound {MAX_ARGV_ITEMS} args / {MAX_ARGV_BYTES} bytes: "
        "pass a directory or a shorter --test-cmd")
