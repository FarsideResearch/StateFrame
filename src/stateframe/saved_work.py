"""The work a stopped attempt left behind, and where a resume keeps it.

A resume rebuilds its working copy from the start snapshot and repeats the recorded
actions on it. A raised step limit repeats nothing: ``run_capsule`` continues the changed
files in a new run, and only a run type that it cannot carry is refused here while the
stopped attempt has changes. Every other resume goes on whatever state the stopped copy is in. The copy is never delivered or applied: only what the
engine rebuilt is. ``saved-work.json`` names it so that the user can be told where it is.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import workcopy
from .storage_gc import _write_json_atomic

RECORD = "saved-work.json"


class SavedWorkError(RuntimeError):
    """The saved work cannot be read, so continuing would lose it."""


def _files(root: Path) -> dict[str, str]:
    """relative path -> digest of every file the working copy rules treat as product."""
    work = workcopy.WorkCopy(original=root, copy=root)
    hashes = {}
    for path in workcopy.changed_files(work):  # an empty baseline lists every file
        hashes[path] = workcopy._hash_file(root / path)
    return hashes


def changes(parent: Path, tree: Path) -> dict[str, bytes | None]:
    """``tree`` against ``parent``: new bytes per changed path, None for a deleted one."""
    before, after = _files(parent), _files(tree)
    changed: dict[str, bytes | None] = {
        path: (tree / path).read_bytes() for path, digest in after.items() if before.get(path) != digest}
    changed.update({path: None for path in before if path not in after})
    return changed


def _record(run: Path) -> dict | None:
    path = run / RECORD
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not isinstance(record.get("source"), str):
        raise TypeError(f"{RECORD} is damaged")
    return record


def _had_work(folder: Path) -> bool:
    """Whether the attempt whose records are in ``folder`` reported any changed file."""
    diff = folder / "final.diff"
    if diff.is_file() and diff.stat().st_size:
        return True
    summary = folder / "summary.json"
    return summary.is_file() and bool(json.loads(summary.read_text(encoding="utf-8")).get("files_changed"))


def unreplayed(run: Path, records: Path) -> dict[str, bytes | None]:
    """The changes a resume that repeats nothing would drop: new bytes per path, None for a deleted one."""
    try:
        workspace = records / "workspace"
        if not workspace.is_dir():
            if _had_work(records):
                raise SavedWorkError(f"cannot resume: the saved work is missing ({workspace}); nothing was changed")
            return {}
        return changes(run / "parent", workspace)
    except (OSError, ValueError, TypeError, AttributeError, workcopy.WorkCopyError) as error:
        raise SavedWorkError(f"cannot resume: the saved work cannot be read ({error}); "
                             "nothing was changed") from error


def already_in(repo: Path, changed: dict[str, bytes | None]) -> bool:
    """Whether the repository already holds every one of these changes."""
    try:
        for path, data in changed.items():
            target = repo / path
            if target.is_symlink():
                return False
            if data is None:
                if target.exists():
                    return False
            elif not target.is_file() or target.read_bytes() != data:
                return False
    except OSError:
        return False
    return True


def how_to_continue(changed: dict[str, bytes | None], workspace: Path, repo: Path, limit: int = 20) -> str:
    """What the user does to carry these changes into a new run."""
    if already_in(repo, changed):
        return (f"Those changes are already in your repository ({repo}), so do not apply them again: "
                "start a new run there with a larger --max-turns")

    def names(paths: list[str]) -> str:
        more = f" and {len(paths) - limit} more (compare {workspace} with {workspace.parent / 'parent'})"
        return ", ".join(paths[:limit]) + (more if len(paths) > limit else "")

    written = sorted(path for path, data in changed.items() if data is not None)
    deleted = sorted(path for path, data in changed.items() if data is None)
    steps = []
    if written:
        steps.append(f"copy the content of these files from {workspace} over the same paths in your "
                     f"repository ({repo}): {names(written)}")
    if deleted:
        steps.append(f"delete these files from your repository: {names(deleted)}")
    return ("To continue from the saved work, " + "; ".join(steps)
            + "; then start a new run with a larger --max-turns")


def record(run: Path, archive: Path) -> bool:
    """Note where the stopped attempt's working copy is about to be kept. Never refuses and never raises.

    Nothing is read from the copy: a replay rebuilds from the start snapshot and the recorded
    actions, so a missing, unreadable or unchanged copy must not stand in its way.
    """
    try:
        _write_json_atomic(run / RECORD, {
            "source": (archive / "workspace").relative_to(run).as_posix(), "attempt": int(archive.name) + 1})
    except (OSError, ValueError):
        return False
    return True


def kept(run: Path) -> Path | None:
    """The recorded copy, when it exists and really differs from the starting files."""
    try:
        noted = _record(run)
        if noted is None:
            return None
        copy = run / noted["source"]
        if not copy.is_dir() or _files(run / "parent") == _files(copy):
            return None
    except (OSError, ValueError, TypeError, AttributeError, workcopy.WorkCopyError):
        return None
    return copy
