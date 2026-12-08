"""Host-owned byte comparisons for originally present test resources."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

try:
    from . import kernel_task_test_unlock as _unlock
except ImportError:  # loaded as a top-level engine module
    import kernel_task_test_unlock as _unlock


def _test_path(relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != relative:
        raise ValueError("invalid original test path")
    return path


def changed_original_tests(root: Path, expected: Mapping[str, str]) -> list[str]:
    """Compare exact file bytes with the trusted starting inventory, failing closed."""
    changed = []
    for relative, digest in expected.items():
        path = _test_path(relative)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid original test hashes")
        actual = None
        try:
            candidate = root / path
            if candidate.parent.resolve() == root / path.parent:
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(candidate, flags), "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except (OSError, RuntimeError):
            pass
        if actual != digest:
            changed.append(relative)
    return sorted(changed)


ORIGINAL_TESTS_CHANGED = "ORIGINAL_TESTS_CHANGED"


def authorized_test_integrity(root: Path, row: Mapping[str, object]) -> str:
    """Per-test check for files the task unlocked: unnamed tests must stay byte-identical."""
    records = row.get(_unlock.RECORD_KEY)
    if records is None and isinstance(row.get("public_row"), Mapping):
        records = row["public_row"].get(_unlock.RECORD_KEY)
    return _unlock.integrity_message(root, records)


def original_test_integrity(root: Path, row: Mapping[str, object]) -> str:
    expected = row.get("original_test_hashes")
    changed = (changed_original_tests(root.resolve(), expected)
               if isinstance(expected, Mapping) and expected else [])
    if changed:
        return (f"{ORIGINAL_TESTS_CHANGED}: restore the original test bytes before verifying or submitting: "
                + ", ".join(changed))
    return authorized_test_integrity(root, row)


def original_test_refusal(root: Path, row: Mapping[str, object]) -> str:
    mode = row.get("protect_tests", "all")
    if mode == "all":
        return original_test_integrity(root, row)
    return authorized_test_integrity(root, row) if mode == "task" else ""


def runtime_original_test_refusal(runtime: object) -> str:
    owner = getattr(runtime, "owner", None)
    root, row = getattr(owner, "root", None), getattr(owner, "task_row", None)
    return original_test_refusal(Path(root), row) if root is not None and isinstance(row, Mapping) else ""


def changed_capture_tests(files: Mapping[str, bytes | None],
                          original_tests: Mapping[str, str]) -> list[str]:
    """Find changes and deletions of original tests in a candidate overlay."""
    return sorted(path for path in files.keys() & original_tests.keys()
                  if (data := files[path]) is None
                  or hashlib.sha256(data).hexdigest() != original_tests[path])


_parent: Path | None = None
_check_view: ContextVar[tuple[Path, tuple[str, ...]] | None] = ContextVar("pinned_check_view", default=None)
_check_cache_names = frozenset({"__pycache__", ".pytest_cache", ".test-tmp"})


def configure_parent(parent: Path) -> None:
    """Bind the host's snapshot for this engine process."""
    global _parent
    _parent = parent.resolve()


def pinned_sources(expected: Mapping[str, str], paths: Iterable[str], *,
                   parent: Path | None = None) -> dict[str, bytes]:
    """Load exact, hash-verified bytes from the trusted parent snapshot."""
    parent = parent or _parent
    if parent is None:
        raise ValueError("original test snapshot is unavailable")
    sources = {}
    for path in paths:
        digest = expected[path]
        if changed_original_tests(parent, {path: digest}):
            raise ValueError(f"pinned original test is unavailable: {path}")
        raw = (parent / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"pinned original test changed while reading: {path}")
        sources[path] = raw
    return sources


def _replaceable_path(root: Path, relative: str) -> tuple[Path, int | None]:
    """Replace a file inside a disposable check tree without following workspace links."""
    path = _test_path(relative)
    directory = root
    for part in path.parts[:-1]:
        directory /= part
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            directory.unlink()
        directory.mkdir(exist_ok=True)
    target = root / path
    mode = (stat.S_IMODE(target.stat().st_mode)
            if not target.is_symlink() and target.is_file() else None)
    if target.is_symlink() or not target.is_dir():
        target.unlink(missing_ok=True)
    else:
        shutil.rmtree(target)
    return target, mode


def write_check_source(root: Path, relative: str, raw: bytes) -> None:
    target, mode = _replaceable_path(root, relative)
    target.write_bytes(raw)
    if mode is not None:
        target.chmod(mode)


def overlay_original_tests(root: Path, expected: Mapping[str, str], *,
                           parent: Path | None = None) -> tuple[str, ...]:
    """Reinstate the parent tests in a private copy and return the edited paths."""
    changed = tuple(changed_original_tests(root.resolve(), expected))
    if changed:
        parent = parent or _parent
        if parent is None:
            raise ValueError("original test snapshot is unavailable")
        for path in changed:
            if changed_original_tests(parent, {path: expected[path]}):
                raise ValueError(f"pinned original test is unavailable: {path}")
            target, _ = _replaceable_path(root, path)
            shutil.copy2(parent / path, target)
            cache = target.parent / "__pycache__"
            if target.suffix == ".py" and cache.is_dir() and not cache.is_symlink():
                for bytecode in cache.iterdir():
                    if (bytecode.name.startswith(target.stem + ".") and bytecode.suffix == ".pyc"
                            and (not bytecode.is_dir() or bytecode.is_symlink())):
                        bytecode.unlink()
        if changed_original_tests(root.resolve(), expected):
            raise ValueError("could not materialize pinned original tests")
    return changed


def check_copy_ignore(_directory: str, names: list[str]) -> set[str]:
    return _check_cache_names.intersection(names)


@contextmanager
def pinned_check_view(root: Path, row: Mapping[str, object]) -> Iterator[Path]:
    """Use a private view when originals differ, leaving authored bytes in the worker."""
    expected = row.get("original_test_hashes")
    if row.get("protect_tests", "all") == "all" or not expected or edited_check_paths(root):
        yield root
        return
    if not changed_original_tests(root.resolve(), expected):
        yield root
        return
    with tempfile.TemporaryDirectory(prefix="stateframe-pinned-tests-", dir=root.parent) as scratch:
        view = Path(scratch) / "repo"
        shutil.copytree(root, view, symlinks=True, ignore=check_copy_ignore)
        changed = overlay_original_tests(view, expected)
        token = _check_view.set((view, changed))
        try:
            yield view
        finally:
            _check_view.reset(token)


def edited_check_paths(root: Path) -> tuple[str, ...]:
    active = _check_view.get()
    return active[1] if active is not None and active[0] == root else ()


def pytest_failures(output: str, paths: Iterable[str]) -> dict[str, int]:
    """Count distinct failing pytest identities attributed to the given paths."""
    paths = set(paths)
    failures: dict[str, set[str]] = {}
    for line in output.splitlines():
        match = re.match(r"^(?:FAILED|ERROR) (.+?)(?: - |$)", line)
        if match is None:
            continue
        node = match[1].removeprefix("./")
        path = node.partition("::")[0]
        if path in paths:
            failures.setdefault(path, set()).add(node)
    return {path: len(nodes) for path, nodes in failures.items()}


def report_failures(outcomes: Mapping[str, str], paths: Iterable[str]) -> dict[str, int]:
    paths = set(paths)
    failures: dict[str, int] = {}
    for node, outcome in outcomes.items():
        path = node.partition("::")[0]
        if path in paths and outcome == "failed":
            failures[path] = failures.get(path, 0) + 1
    return failures


def generic_failures(output: str, paths: Iterable[str], command: Iterable[str]) -> dict[str, int]:
    paths = set(paths)
    failures = pytest_failures(output, paths)
    argv = tuple(command)
    if not failures and argv:
        executable = argv[0].removeprefix("./")
        script = (argv[1].removeprefix("./")
                  if len(argv) > 1 and Path(executable).name in {"sh", "bash"} else executable)
        if script in paths:
            failures[script] = 1
    return failures


def contested_note(path: str, count: int) -> str:
    return f"contested original {path}: modified; pinned version fails {count}"


def record_contested(runtime: object, edited: Iterable[str], failures: Mapping[str, int], *,
                     passed: Iterable[str] = ()) -> tuple[str, ...]:
    """Record failure-state transitions and queue one user notice per transition."""
    edited = set(edited)
    if runtime is None:
        return tuple(contested_note(path, count) for path, count in sorted(failures.items())
                     if path in edited and count > 0)
    current = getattr(runtime, "_contested_original_counts", {})
    pending = getattr(runtime, "_contested_original_pending", {})
    notes = []
    for path in (current.keys() - edited) | (set(passed) - failures.keys()):
        current.pop(path, None)
    for path in sorted(edited & failures.keys()):
        count = failures[path]
        if count > 0 and current.get(path) != count:
            current[path] = count
            pending[path] = contested_note(path, count)
            notes.append(pending[path])
            runtime.journal.emit("contested_original", path=path, failures=count,
                                 note=pending[path], dispatch=False)
    if current or pending:
        runtime._contested_original_counts = current
        runtime._contested_original_pending = pending
    return tuple(notes)


def contested_notices_for_request(runtime: object, request_id: str) -> list[dict[str, str]]:
    """Retain the notice for re-rendering the same decision, then consume it."""
    last_id, last_notes = getattr(runtime, "_contested_original_request", ("", ()))
    if request_id == last_id:
        return [{"role": "user", "content": note} for note in last_notes]
    pending = getattr(runtime, "_contested_original_pending", {})
    if not pending:
        return []
    notes = tuple(pending[path] for path in sorted(pending))
    runtime._contested_original_request = (request_id, notes)
    pending.clear()
    return [{"role": "user", "content": note} for note in notes]
