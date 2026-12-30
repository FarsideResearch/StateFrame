"""Put the saved work of an earlier run into a fresh worker, once every baseline is pinned.

The host builds the capsule (``stateframe.run_capsule``): plain JSON with the changed files of the
last settled step. Nothing here is pickled or executed. The worker starts from the ORIGINAL files, so
test pins, witness inputs and the diff base are the original ones; only then does the saved work land,
through the same publication path as a shell command's edits. No earlier check result is carried: the
publication retires the current proof, so the checks run again on the restored files.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath

SCHEMA = "stateframe-run-capsule/1"
FILE_NAME = "capsule.json"
MAX_CAPSULE_BYTES = 256 << 20
HOST_CHECKS = "tests/_witness/"  # the host's own checks; never product, never shown to the model

_active: dict[str, bytes | None] | None = None
_start_files: Path | None = None


class CapsuleError(RuntimeError):
    """The capsule is damaged, unsupported or cannot be applied safely."""


def relative_path(value: object) -> str:
    """``value`` when it is a canonical path below the project root, else CapsuleError."""
    if (not isinstance(value, str) or not value or "\0" in value or "\\" in value
            or PurePosixPath(value).is_absolute() or PurePosixPath(value).as_posix() != value
            or any(part in {".", "..", ".git"} for part in PurePosixPath(value).parts)):
        raise CapsuleError(f"capsule has an unsafe path: {str(value)[:120]!r}")
    return value


def encode(files: Mapping[str, bytes | None], **facts: object) -> bytes:
    """Serialize a capsule. ``facts`` are optional fields that a reader may ignore."""
    rows = {}
    for path, data in sorted(files.items()):
        relative_path(path)
        rows[path] = None if data is None else {
            "sha256": hashlib.sha256(data).hexdigest(), "base64": base64.b64encode(data).decode("ascii")}
    return json.dumps({**facts, "schema": SCHEMA, "files": rows}, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def decode(raw: bytes) -> dict[str, bytes | None]:
    """The files of a capsule: new bytes per path, None for a deletion. Unknown extra fields are ignored."""
    if len(raw) > MAX_CAPSULE_BYTES:
        raise CapsuleError("capsule is larger than the supported size")
    try:
        record = json.loads(raw)
    except ValueError as error:
        raise CapsuleError("capsule is not valid JSON") from error
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise CapsuleError("capsule has an unsupported schema")
    rows = record.get("files")
    if not isinstance(rows, dict):
        raise CapsuleError("capsule has no file list")
    files: dict[str, bytes | None] = {}
    for path, row in rows.items():
        relative_path(path)
        if row is None:
            files[path] = None
            continue
        try:
            data = base64.b64decode(row["base64"], validate=True)
            matches = hashlib.sha256(data).hexdigest() == row["sha256"]
        except (KeyError, TypeError, ValueError) as error:
            raise CapsuleError(f"capsule entry is malformed: {path}") from error
        if not matches:
            raise CapsuleError(f"capsule entry does not match its digest: {path}")
        files[path] = data
    return files


def configure(run: Path, expected_sha256: object) -> None:
    """Read the run's capsule and hold it for ``restore``; the spec names the exact bytes."""
    global _active, _start_files
    path = Path(run) / FILE_NAME
    if path.is_symlink() or not path.is_file():
        raise CapsuleError("capsule file is missing")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise CapsuleError("capsule file changed after the run was set up")
    _active, _start_files = decode(raw), Path(run) / "parent"


def destinations(root: Path, files: Mapping[str, bytes | None]) -> dict[str, Path]:
    """Where each file goes below ``root``, or CapsuleError when the set cannot be put in place there.

    Deletions are applied first, so a deleted file may make room for a directory and the reverse.
    """
    gone = {root / path for path, data in files.items() if data is None}
    written = {root / path for path, data in files.items() if data is not None}
    targets = {}
    for path, data in files.items():
        target = targets[path] = root / path
        for parent in target.parents:
            if parent == root:
                break
            blocked = parent.exists() and not parent.is_dir() and (parent not in gone or data is None)
            if parent.is_symlink() or blocked or (data is not None and parent in written):
                raise CapsuleError(f"capsule path crosses a link or a file: {path}")
        cleared = data is not None and target.is_dir() and all(
            item in gone or "__pycache__" in item.relative_to(target).parts
            or (item.is_dir() and not item.is_symlink()) for item in target.rglob("*"))
        if target.is_symlink() or (target.exists() and not target.is_file() and not cleared):
            raise CapsuleError(f"capsule path is not a regular file: {path}")
    return targets


def _clear_directory(target: Path) -> None:
    """Remove a directory whose files were all deleted, with any bytecode cache in it; a file takes its place."""
    for item in sorted(target.rglob("*"), reverse=True):
        if item.is_dir() and not item.is_symlink():
            item.rmdir()
        elif "__pycache__" in item.relative_to(target).parts:
            item.unlink()
    target.rmdir()


def _write(target: Path, data: bytes) -> None:
    mode = target.stat().st_mode & 0o777 if target.exists() else 0o644
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".capsule-", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.chmod(name, mode)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _check_imports(runtime) -> None:
    """Record the import check of the restored files; the first request reuses it.

    A run normally records which imports already failed on the starting files before anything is edited.
    Here that is only needed, and only done, when an import of the restored files fails.
    """
    from kernel_ship_tree_smoke import apply_baseline, run_smoke

    result = runtime.ship_tree_smoke()
    if result.status != "FAIL" or _start_files is None:
        return
    start = run_smoke(_start_files, result.declared_scope or result.checked)
    if not start.probe_complete:
        return
    baseline = replace(start, dependency_identity=result.dependency_identity,
                       environment_identity=result.environment_identity,
                       resolver_identity=result.resolver_identity)
    runtime._ship_tree_baseline = baseline
    runtime.journal.emit("import_smoke_baseline", producer="kernel_run_capsule", mechanism_id="N14",
                         result=baseline.as_dict(), dispatch=False)
    runtime._publish_ship_tree_smoke(apply_baseline(result, baseline))


def is_product(name: str) -> bool:
    """Whether a run delivers this path; the host's own checks and ignored files are never delivered."""
    from stateframe.workcopy import frame_source_path_allowed

    return frame_source_path_allowed(name) and not name.startswith(HOST_CHECKS)


def is_text(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeError:
        return False
    return True


def closest_file(old: str, before: bytes | None, names: Iterable[str], root: Path) -> str | None:
    """The file that takes the place of the deleted ``old``, or None when no delivered text file is left.

    The first rule that tells two files apart decides: the same bytes as ``old`` had; not a test; inside a
    package named after it (``core.py`` -> ``core/``); the same file name; the same suffix; the same
    folder; then the path in alphabetical order.
    """
    start = PurePosixPath(old)

    def rank(name: str) -> tuple[bool, bool, bool, bool, bool, bool, str]:
        path = PurePosixPath(name)
        test = path.name.startswith("test_") or path.stem.endswith("_test") or bool({"test", "tests"} & set(path.parts))
        return (before is None or (root / name).read_bytes() != before, test,
                start.with_suffix("") not in path.parents and start not in path.parents,
                path.name != start.name, path.suffix != start.suffix, path.parent != start.parent, name)

    return min((name for name in names if is_product(name) and (root / name).is_file()
                and is_text((root / name).read_bytes())), key=rank, default=None)


def _replace_target(runtime, root: Path, old: str, written: list[str]) -> Path:
    """Give the run a new starting file after the restored work deleted it: no request can be built without one.

    A restored file is preferred. Without one, a starting file that is still there is used. Only the
    user's own files are looked at, because the worker may hold checks of the host.
    """
    start = _start_files
    before = (start / old).read_bytes() if start is not None and (start / old).is_file() else None
    chosen = closest_file(old, before, written, root)
    if chosen is None and start is not None:
        left = (path.relative_to(start).as_posix() for path in start.rglob("*") if path.is_file())
        chosen = closest_file(old, None, (name for name in left if not (root / name).is_symlink()), root)
    if chosen is None:
        raise CapsuleError(f"the saved work deleted {old}, where the task started, and no text file is left to go on from")
    runtime.target = root / chosen
    # Reviews compare with this text, so it has to be the same file as it was at the start.
    original = start / chosen if start is not None else None
    data = original.read_bytes() if original is not None and original.is_file() else b""
    runtime._turtle_baseline_source = data.decode("utf-8") if is_text(data) else ""
    if (series := getattr(runtime, "frame_series", None)) is not None:
        series.bind_target(chosen, getattr(runtime.owner, "fn", ""))
    refresh = getattr(runtime, "_refresh_bound_edit_target", None)
    if callable(refresh):
        refresh()
    runtime.journal.emit("run_capsule_target_replaced", producer="kernel_run_capsule", deleted=old, path=chosen,
                         dispatch=False)
    return runtime.target


def restore(root: Path, runtime, bolt, created: set[str],
            delivery) -> tuple[Path | None, tuple[str, ...]]:
    """Apply the held capsule to the worker once and publish it as host edits.

    Returns the target path when a restored deletion moved it (else None), and the changed paths.
    """
    global _active
    files, _active = _active, None
    if files is None:
        return None, ()  # not a continuation, or already restored
    root = Path(root)
    targets = destinations(root, files)
    changed, new, deleted = [], [], []
    for path, data in files.items():
        target = targets[path]
        before = target.read_bytes() if target.is_file() else None
        if before == data:
            continue
        changed.append(path)
        if data is None:
            deleted.append(path)
        elif before is None:
            new.append(path)
    if not changed:
        runtime.journal.emit("run_capsule_restored", producer="kernel_run_capsule", changed=0, created=0,
                             deleted=0, dispatch=False)
        return None, ()
    if delivery is not None:
        # Capture zero is the starting tree by contract, so record it before the saved work lands.
        delivery.capture(root, 0)
    for path in deleted:
        targets[path].unlink()
    for path in changed:
        if (data := files[path]) is not None:
            if targets[path].is_dir():
                _clear_directory(targets[path])
            _write(targets[path], data)
    checks_imports = getattr(runtime, "stateframe_ship_tree_smoke_mode", "off") == "on"
    if checks_imports:
        runtime._ship_tree_touched.extend(changed)  # these are not the starting files
    from kernel_shell_tool import publish_host_effects

    started_from = getattr(runtime, "target", None)
    target = publish_host_effects(runtime, bolt, created, changed=tuple(changed), created_paths=tuple(new),
                                  deleted=tuple(deleted), name="")
    if started_from is not None and getattr(runtime, "target", None) is None:
        old = Path(os.path.realpath(started_from)).relative_to(os.path.realpath(root)).as_posix()
        target = _replace_target(runtime, root, old, [path for path in changed if files[path] is not None])
    observation = f"saved work restored from an earlier run: {', '.join(changed)}"
    bolt.receipt("shell_effect", "continue", observation, "APPLIED", observation,
                 changed_paths=tuple(changed),
                 effects=tuple({"path": path, "change": "delete" if path in deleted else
                                "create" if path in new else "modify"} for path in changed))
    invalidate = getattr(runtime, "_invalidate_binding_cache", None)
    if callable(invalidate):
        invalidate()
    if checks_imports:
        _check_imports(runtime)
    if delivery is not None:
        # A stop before the first new edit must still deliver the saved work.
        delivery.capture(root, 1)
    runtime.journal.emit("run_capsule_restored", producer="kernel_run_capsule", changed=len(changed),
                         created=len(new), deleted=len(deleted), dispatch=False)
    return target, tuple(changed)


__all__ = ["FILE_NAME", "HOST_CHECKS", "SCHEMA", "CapsuleError", "closest_file", "configure", "decode", "destinations",
           "encode", "is_product", "is_text", "relative_path", "restore"]
