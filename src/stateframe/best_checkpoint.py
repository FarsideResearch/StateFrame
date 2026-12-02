"""Choose the best unsealed capture instead of the last one.

A run that ends without a submission seal (turn limit, time budget, cut) used to deliver its
newest capture even when an earlier capture was clean and the newest one had broken the package.
With STATEFRAME_BEST_CHECKPOINT=on, candidates are the baseline (index 0) plus every capture,
each materialized on a scratch copy of the baseline and scored as (parse+import clean,
baseline-passing tests still passing). Best score wins; ties go to the newest index.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .storage_gc import _write_json_atomic

SWITCH = "STATEFRAME_BEST_CHECKPOINT"
REPORT_NAME = "best-checkpoint.json"
DEFAULT_PACKAGE_ROOTS: tuple[str, ...] = ("", "src")
IMPORT_TIMEOUT_S = 120
# Wall budget for scoring captures (the baseline is always scored); two hung imports at most.
SCORE_BUDGET_S = 2 * IMPORT_TIMEOUT_S
IMPORT_ERROR_CHARS = 1200
_IGNORED_NAMES = (".git", "__pycache__", ".pytest_cache")
_ENGINE_DIR = Path(__file__).resolve().parent / "engine"
# -I drops the cwd from sys.path, so the child puts the import roots first explicitly.
_IMPORT_SCRIPT = (
    "import importlib, json, sys\n"
    "payload = json.loads(sys.argv[1])\n"
    "sys.path[:0] = payload['roots']\n"
    "for name in payload['modules']:\n"
    "    importlib.import_module(name)\n"
)

TestRunner = Callable[[Path], frozenset[str]]


class CaptureError(ValueError):
    """A capture is unusable. Messages are safe for the run's error channel."""


class BaselineUnclean(RuntimeError):
    """The baseline itself fails parse or import, so there is no clean reference to choose against."""


@contextlib.contextmanager
def workspace_engine_imports() -> Iterator[None]:
    """Make the standalone engine's codec modules importable while a workspace record is decoded."""
    path = str(_ENGINE_DIR)
    add = path not in sys.path
    if add:
        sys.path.insert(0, path)
    try:
        yield
    finally:
        if add:
            sys.path.remove(path)


def enabled(value: object, *, sealed: bool) -> bool:
    """True only for an unsealed run whose recorded switch value is "on". A seal always wins."""
    if sealed:
        return False
    return str(value if value is not None else "off").strip().lower() == "on"


def capture_paths(run: Path) -> list[Path]:
    """Capture files in capture order (NNNN.json, oldest first)."""
    folder = run / "worker" / "candidates"
    return sorted(folder.glob("[0-9][0-9][0-9][0-9].json")) if folder.is_dir() else []


def export_capture(run: Path, path: Path) -> dict[str, bytes | None]:
    """Export one capture as {relative path: bytes, or None for a deletion}.

    Workspace records (with "schema") go through the engine codec. Older captures carry files_base64.
    CaptureError is raised for unusable records; OSError and ValueError propagate as before.
    """
    record = json.loads(path.read_text())
    if isinstance(record, dict) and "schema" in record:
        try:
            with workspace_engine_imports():
                from .engine.kernel_workspace_candidate import export_candidate

                return export_candidate(run, path, parent=run / "parent")
        except (OSError, TypeError, ValueError) as error:
            raise CaptureError("candidate workspace record is unavailable") from error
    files = record.get("files_base64") if isinstance(record, dict) else None
    if not isinstance(files, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                             for k, v in files.items()):
        raise CaptureError("malformed candidate capture")
    deletes = record.get("deleted_files", [])
    if not isinstance(deletes, list) or not all(isinstance(p, str) for p in deletes):
        raise CaptureError("malformed candidate capture deletions")
    if set(files) & set(deletes):
        raise CaptureError("candidate capture writes and deletes overlap")
    return {**{name: base64.b64decode(data, validate=True) for name, data in files.items()},
            **{name: None for name in deletes}}


def score_tree(root: Path, changed: Sequence[str],
               package_roots: Sequence[str] = DEFAULT_PACKAGE_ROOTS) -> tuple[bool, str | None]:
    """(parse_ok, import_error). The import check runs only when every changed .py parses.

    import_error is None when the import passed or was not attempted, so check parse_ok first.
    """
    parse_error, import_error = _score(root, changed, package_roots)
    return parse_error is None, import_error


def _is_test_path(rel: str) -> bool:
    parts = Path(rel).parts
    name = parts[-1] if parts else rel
    return (any(part in {"tests", "test", "testing"} for part in parts[:-1])
            or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py")


def _score(root: Path, changed: Sequence[str],
           package_roots: Sequence[str]) -> tuple[str | None, str | None]:
    root = root.resolve()
    # Only the product is scored. Test files (the visible suite and the model's own witness tests,
    # e.g. tests/_witness/) may import names the product does not define yet; counting them made
    # every capture "broken" on a 0.11.12 perms run and delivered a near-starter tree.
    py = sorted({rel for rel in changed if rel.endswith(".py") and not _is_test_path(rel)})
    for rel in py:
        path = root / rel
        if not path.is_file():
            continue  # a deletion: nothing to parse
        try:
            ast.parse(path.read_bytes(), filename=rel)
        except (SyntaxError, ValueError) as error:
            return f"{rel}: {type(error).__name__}: {error}", None
    roots, modules = _import_plan(root, py, package_roots)
    if not modules:
        return None, None
    return None, _run_import_child(root, roots, modules)


def _import_plan(root: Path, py: Sequence[str],
                 package_roots: Sequence[str]) -> tuple[list[str], list[str]]:
    """Top-level packages holding a changed file, plus the changed submodules that still exist.

    A deleted module is not imported by name, but its package is, so a broken __init__ still shows.
    """
    bases = sorted({base.strip("/") for base in package_roots}, key=len, reverse=True)
    modules: list[str] = []

    def add(name: str) -> None:
        if name not in modules:
            modules.append(name)

    for rel in py:
        for base in bases:
            prefix = f"{base}/" if base else ""
            if not rel.startswith(prefix):
                continue
            segments = rel[len(prefix):].split("/")
            exists = (root / rel).is_file()
            if len(segments) == 1:
                # A loose module at the import root, e.g. util.py.
                if exists:
                    add(segments[0][:-3])
                break
            top = segments[0]
            if not (root / prefix / top / "__init__.py").is_file():
                break
            add(top)
            if exists:
                parts = segments[:-1] + [segments[-1][:-3]]
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                add(".".join(parts))
            break
    modules.sort(key=lambda name: name.count("."))
    roots: list[str] = []
    for base in bases:
        directory = str((root / base).resolve())
        if directory not in roots:
            roots.append(directory)
    return roots, modules


def _run_import_child(root: Path, roots: Sequence[str], modules: Sequence[str]) -> str | None:
    payload = json.dumps({"roots": list(roots), "modules": list(modules)})
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _IMPORT_SCRIPT, payload],
            cwd=root, capture_output=True, text=True, timeout=IMPORT_TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired:
        return f"package import timed out after {IMPORT_TIMEOUT_S}s"
    except OSError as error:
        return f"could not start import check: {error.strerror or error}"
    if completed.returncode == 0:
        return None
    tail = [line.strip() for line in (completed.stderr or "").strip().splitlines()[-4:]]
    return (" | ".join(tail))[-IMPORT_ERROR_CHARS:] or f"import check exited {completed.returncode}"


def _materialize(baseline: Path, files: Mapping[str, bytes | None], destination: Path) -> None:
    """Copy the baseline to destination and apply a candidate's writes and deletions."""
    shutil.copytree(baseline, destination, symlinks=True,
                    ignore=shutil.ignore_patterns(*_IGNORED_NAMES))
    for name, data in files.items():
        relative = Path(name)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise CaptureError(f"unsafe capture path: {name}")
        target = destination / relative
        if data is None:
            if target.is_file() or target.is_symlink():
                target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


@dataclass
class _Candidate:
    index: int
    name: str | None
    files: dict[str, bytes | None] | None = None
    export_error: str | None = None
    skipped: str | None = None
    parse_error: str | None = None
    import_error: str | None = None
    tests_kept: int | None = None

    @property
    def clean(self) -> bool:
        return (self.files is not None and self.export_error is None and self.skipped is None
                and self.parse_error is None and self.import_error is None)

    def score(self) -> tuple[bool, int]:
        return (self.clean, self.tests_kept or 0)

    def row(self) -> dict[str, object]:
        return {"index": self.index, "capture": self.name, "parse_ok": self.parse_error is None,
                "parse_error": self.parse_error, "import_error": self.import_error,
                "export_error": self.export_error, "skipped": self.skipped, "tests_kept": self.tests_kept,
                "score": [self.clean, self.tests_kept or 0]}


def _baseline_python(root: Path) -> list[str]:
    """Every .py in the baseline, so checkpoint 0 gets the same parse and import check as a capture."""
    found = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if not any(part in _IGNORED_NAMES for part in relative.parts):
            found.append(relative.as_posix())
    return sorted(found)


def _reason(best: _Candidate, candidates: Sequence[_Candidate], tests_evaluated: bool) -> str:
    if best.index == 0:
        if not any(c.clean for c in candidates[1:]):
            return "no capture parses and imports cleanly; delivering the baseline"
        return "clean captures lost to the baseline on baseline-passing tests; delivering the baseline"
    if best.index == candidates[-1].index:
        return f"newest capture {best.index} is clean and scores best"
    tail = ("later captures fail parse, import, or keep fewer baseline tests" if tests_evaluated
            else "later captures fail parse or import")
    return f"capture {best.index} is the newest best-scoring candidate; {tail}"


def choose(run: Path, baseline_dir: Path, test_runner: TestRunner | None = None, *,
           package_roots: Sequence[str] = DEFAULT_PACKAGE_ROOTS,
           ) -> tuple[int, dict[str, bytes | None], dict[str, object]]:
    """Pick the delivered candidate: (index, files to apply on the baseline, report).

    test_runner(root) returns the passing test ids of a materialized tree. It runs only on clean
    captures, newest first, and stops at the first that keeps every baseline-passing test.
    Scratch copies live under the run dir and are removed as each candidate finishes.
    """
    candidates = [_Candidate(0, None, files={})]
    for number, path in enumerate(capture_paths(run), start=1):
        candidate = _Candidate(number, path.name)
        try:
            candidate.files = export_capture(run, path)
        except (OSError, ValueError) as error:
            candidate.export_error = str(error) or type(error).__name__
        candidates.append(candidate)
    with tempfile.TemporaryDirectory(prefix=".best-checkpoint-", dir=run) as scratch_name:
        scratch = Path(scratch_name)
        baseline_changed = _baseline_python(baseline_dir)
        # Without a test runner the score is binary (clean or not) and ties go to the newest capture,
        # so the newest clean capture wins: score the baseline, then captures newest first, and stop
        # at the first clean one. A hanging import costs one IMPORT_TIMEOUT_S per capture scored, so
        # the walk also stops once SCORE_BUDGET_S is spent; unscored captures are reported as skipped.
        # The baseline (checkpoint 0) is scored last and only when no capture came out clean: it is
        # chosen only then, and skipping it saves one import walk on every ordinary run.
        order = [*reversed(candidates[1:]), candidates[0]] if test_runner is None else candidates
        deadline = time.monotonic() + SCORE_BUDGET_S
        found_clean_capture = False
        for candidate in order:
            if candidate.files is None:
                continue
            if test_runner is None and found_clean_capture:
                candidate.skipped = ("baseline not needed: a capture is clean" if candidate.index == 0
                                     else "newer clean capture already chosen")
                continue
            if candidate.index and time.monotonic() > deadline:
                candidate.skipped = f"score budget {SCORE_BUDGET_S}s spent"
                continue
            tree = scratch / f"c{candidate.index}"
            try:
                _materialize(baseline_dir, candidate.files, tree)
            except CaptureError as error:
                candidate.export_error = str(error)
                continue
            changed = baseline_changed if candidate.index == 0 else list(candidate.files)
            try:
                candidate.parse_error, candidate.import_error = _score(tree, changed, package_roots)
            finally:
                shutil.rmtree(tree, ignore_errors=True)
            found_clean_capture = found_clean_capture or (candidate.index > 0 and candidate.clean)
        if (test_runner is not None or not found_clean_capture) and not candidates[0].clean:
            raise BaselineUnclean(candidates[0].parse_error or candidates[0].import_error or "baseline unusable")
        if test_runner is not None:
            baseline_tree = scratch / "baseline"
            _materialize(baseline_dir, {}, baseline_tree)
            try:
                baseline_passing = frozenset(test_runner(baseline_tree))
            finally:
                shutil.rmtree(baseline_tree, ignore_errors=True)
            candidates[0].tests_kept = len(baseline_passing)
            for candidate in reversed(candidates[1:]):
                if not candidate.clean:
                    continue
                tree = scratch / f"t{candidate.index}"
                _materialize(baseline_dir, candidate.files or {}, tree)
                try:
                    passing = frozenset(test_runner(tree))
                finally:
                    shutil.rmtree(tree, ignore_errors=True)
                candidate.tests_kept = len(passing & baseline_passing)
                if candidate.tests_kept == len(baseline_passing):
                    break
    best = max(candidates, key=lambda c: (c.score(), c.index))
    report: dict[str, object] = {
        "chosen": best.index,
        "last_capture": candidates[-1].index,
        "reason": _reason(best, candidates, test_runner is not None),
        "candidates": [c.row() for c in candidates],
    }
    return best.index, dict(best.files or {}), report


def write_report(run: Path, report: Mapping[str, object]) -> None:
    _write_json_atomic(run / REPORT_NAME, dict(report))


def summary_line(report: Mapping[str, object]) -> str:
    chosen = report["chosen"]
    target = "baseline" if chosen == 0 else f"capture {chosen}"
    return f"best checkpoint: delivering {target} of {report['last_capture']} ({report['reason']})"
