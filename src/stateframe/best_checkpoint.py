"""Choose the best unsealed capture instead of the last one.

A run that ends without a submission seal delivers the last full public pass if the engine
published one. Otherwise, with STATEFRAME_BEST_CHECKPOINT=on, candidates are the baseline (index 0) plus every capture,
each graded in a scratch copy with pinned originals. Rank clean captures by retained baseline
passes, passing originals, and passing new tests. Ties go to the newest index.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import json
import lzma
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from .engine.kernel_original_tests import changed_capture_tests, changed_original_tests
from .storage_gc import _write_json_atomic
from .test_runners import load_pytest_discovery, original_test_paths, repository_paths
from .workcopy import _hash_file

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
_IMPORT_EXCEPTION = "stateframe:module-import-exception"
_IMPORT_SCRIPT = (
    "import importlib, json, sys\n"
    "payload = json.loads(sys.argv[1])\n"
    "sys.path[:0] = payload['roots']\n"
    "try:\n"
    "    for name in payload['modules']:\n"
    "        importlib.import_module(name)\n"
    "except Exception:\n"
    f"    print({_IMPORT_EXCEPTION!r}, flush=True)\n"
    "    raise\n"
)

# A scorer returns this when the tests never executed (collection or import failure). It is "no
# evidence", distinct from an executed 0/N: comparisons never rank it below an executed score.
UNSCORABLE = "unscorable"
TestResult = frozenset[str] | str | None
TestRunner = Callable[[Path], TestResult]
DELIVERY_REASONS = ("last_green", "latest_collecting", "latest_unscorable_error", "starter_only")


@dataclass(frozen=True)
class PinnedChecks:
    """Normal checkpoint scorer, with stricter evidence available for repair comparisons."""

    run: Callable[[Path, bool], TestResult]

    def __call__(self, root: Path) -> TestResult:
        return self.run(root, False)


class PytestPasses(frozenset[str]):
    """Passing IDs, with the full selection retained for broken-starter comparisons."""

    selection: frozenset[str] | None

    def __new__(cls, outcomes: Mapping[str, str]) -> Self:
        passes = super().__new__(cls, (node for node, verdict in outcomes.items() if verdict == "passed"))
        passes.selection = frozenset(outcomes) if set(outcomes.values()) <= {"passed", "failed"} else None
        return passes


class _ModuleImportError(str):
    """Reported module exception, distinct from probe startup, timeout or abnormal exit."""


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


def plateau_stopped(run: Path) -> bool:
    """True when the run's engine journal recorded a plateau stop.

    A plateau stop delivers the live workspace, so selection must not replace it. Only that
    journaled event counts; other stalled runs keep their selection. An unreadable journal
    is treated as no plateau stop.
    """
    from .engine.kernel_journal_store import journal_paths, open_journal

    try:
        for path in journal_paths(Path(run) / "worker" / "measurement-runs"):
            with open_journal(path) as source:
                for line in source:
                    if '"plateau_stop"' not in line:
                        continue
                    record = json.loads(line)
                    if isinstance(record, dict) and record.get("kind") == "plateau_stop":
                        return True
    except (OSError, UnicodeError, ValueError, EOFError, lzma.LZMAError):
        return False
    return False


def capture_paths(run: Path) -> list[Path]:
    """Capture files in capture order (NNNN.json, oldest first)."""
    folder = run / "worker" / "candidates"
    return sorted((path for path in folder.glob("[0-9]*.json")
                   if 4 <= len(path.stem) <= 16 and path.stem.isascii() and path.stem.isdecimal()),
                  key=lambda path: int(path.stem))


def _public_green_delivery(capture: Path) -> tuple[str, str] | None:
    with workspace_engine_imports():
        from kernel_bridge_evidence import delivery_record

    try:
        record = json.loads(delivery_record(capture).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise CaptureError("cannot read the public green delivery record") from error
    checksum = _hash_file(capture)
    if (not isinstance(record, dict) or record.get("capture") != capture.name
            or record.get("capture_sha256") != checksum
            or not isinstance(record.get("receipt_id"), str) or not record["receipt_id"]
            or not isinstance(record.get("retained_capture"), str)):
        raise CaptureError("public green delivery record does not match the final capture")
    return record["receipt_id"], record["retained_capture"]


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
    detail = (" | ".join(tail))[-IMPORT_ERROR_CHARS:] or f"import check exited {completed.returncode}"
    if completed.returncode == 1 and (completed.stdout or "").endswith(_IMPORT_EXCEPTION + "\n"):
        return _ModuleImportError(detail)
    return detail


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
    originals_passed: int = 0
    new_tests_passed: int = 0
    unscorable: bool = False
    green: bool = False

    @property
    def revision(self) -> str:
        return self.name or "starter"

    @property
    def edited(self) -> bool:
        return bool(self.files)

    @property
    def clean(self) -> bool:
        return (self.files is not None and self.export_error is None and self.skipped is None
                and self.parse_error is None and self.import_error is None)

    def score(self) -> tuple[bool, bool, int, int, int]:
        # Executed passes first: a capture that keeps more starter passes but passes fewer checks
        # overall must not outrank a strictly better executed result.
        return (self.clean, self.tests_kept is not None, self.originals_passed,
                self.tests_kept or 0, self.new_tests_passed)

    def row(self) -> dict[str, object]:
        return {"index": self.index, "capture": self.name, "parse_ok": self.parse_error is None,
                "parse_error": self.parse_error, "import_error": self.import_error,
                "export_error": self.export_error, "skipped": self.skipped, "unscorable": self.unscorable, "tests_kept": self.tests_kept,
                "originals_passed": self.originals_passed, "new_tests_passed": self.new_tests_passed,
                "score": list(self.score())}


def _field(capture: object, name: str, default: object = None) -> object:
    if isinstance(capture, Mapping):
        return capture.get(name, default)
    return getattr(capture, name, default)


def select_delivery(captures: Sequence[object], exit_reason: str) -> tuple[str | None, str]:
    """The one selection rule: (revision, reason) for every exit path.

    captures are oldest first and may start with the starter (index 0). Each needs index, revision,
    and (all optional) green, clean, edited, unscorable, skipped, tests_kept, originals_passed,
    new_tests_passed. Order of preference:
      1. last_green: the newest capture a full public check passed, including a
         verified return to the starter after an edit.
      2. latest_collecting: among edited captures whose tests executed, the best executed score
         (ties to the newest). Never older than the newest collecting capture unless a later one is
         strictly worse on an executed check. Captures with no executed evidence rank last.
      3. latest_unscorable_error: every edited capture failed collection or import, so deliver the
         newest edited tree (never the starter) and let the caller journal an ERROR.
      4. starter_only: no usable edit was ever made.
    revision is None only when there are no captures at all. exit_reason is carried for the caller's
    receipt; selection does not depend on it, so every exit delivers identically.
    """
    del exit_reason
    if not captures:
        return None, "starter_only"
    ordered = sorted(captures, key=lambda c: int(_field(c, "index", 0)))
    starter = ordered[0]

    def revision(capture: object) -> str:
        return str(_field(capture, "revision") or _field(capture, "name") or f"{int(_field(capture, 'index', 0)):04d}")

    edited = [c for c in ordered if int(_field(c, "index", 0)) > 0 and _field(c, "edited", True)
              and not _field(c, "skipped") and not _field(c, "export_error")]
    saw_edit = False
    green = None
    for capture in ordered:
        if _field(capture, "export_error"):
            continue
        index = int(_field(capture, "index", 0))
        saw_edit = saw_edit or bool(_field(capture, "edited", index > 0))
        if (saw_edit and index > 0
                and _field(capture, "green", False) and not _field(capture, "skipped")):
            green = capture
    if green is not None:
        return revision(green), "last_green"
    clean = [c for c in edited if _field(c, "clean", True)]
    executed = [c for c in clean if not _field(c, "unscorable", False)
                and _field(c, "tests_kept") is not None]
    if executed:
        best = max(executed, key=lambda c: (int(_field(c, "originals_passed", 0)),
                                            int(_field(c, "tests_kept", 0) or 0),
                                            int(_field(c, "new_tests_passed", 0)),
                                            int(_field(c, "index", 0))))
        return revision(best), "latest_collecting"
    plain = [c for c in clean if not _field(c, "unscorable", False)]
    if plain:
        return revision(plain[-1]), "latest_collecting"
    # After any edit, parse/import failure is "no evidence" too: deliver the newest edited tree.
    pool = clean or edited
    if pool:
        return revision(pool[-1]), "latest_unscorable_error"
    return revision(starter), "starter_only"


def _baseline_python(root: Path) -> list[str]:
    """Every .py in the baseline, so checkpoint 0 gets the same parse and import check as a capture."""
    found = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if not any(part in _IGNORED_NAMES for part in relative.parts):
            found.append(relative.as_posix())
    return sorted(found)


def _reason(best: _Candidate, candidates: Sequence[_Candidate], tests_evaluated: bool) -> str:
    if any(c.skipped and c.skipped.startswith("original tests changed:") for c in candidates[1:]):
        return f"checkpoint {best.index} selected after excluding captures that changed original tests"
    if best.index and best.unscorable:
        return (f"every edited capture failed test collection; delivering the newest edited tree "
                f"(capture {best.index}), not the starter")
    if best.index == 0:
        if not any(c.clean for c in candidates[1:]):
            return "no capture parses and imports cleanly; delivering the baseline"
        return "clean captures lost to the baseline on baseline-passing tests; delivering the baseline"
    if best.index == candidates[-1].index:
        return f"newest capture {best.index} is clean and scores best"
    tail = ("later captures fail parse, import, or score lower on pinned and new tests" if tests_evaluated
            else "later captures fail parse or import")
    return f"capture {best.index} is the newest best-scoring candidate; {tail}"


def choose(run: Path, baseline_dir: Path, test_runner: TestRunner | None = None, *,
           package_roots: Sequence[str] = DEFAULT_PACKAGE_ROOTS,
           original_tests: Mapping[str, str] | None = None,
           protect_tests: str = "off",
           ) -> tuple[int, dict[str, bytes | None], dict[str, object]]:
    """Pick the delivered candidate: (index, files to apply on the baseline, report).

    test_runner(root) returns the passing test ids of a materialized tree. It runs only on clean
    captures within the scoring budget. Candidate bytes are kept separately for delivery.
    Scratch copies live under the run dir and are removed as each candidate finishes.
    """
    if original_tests is None:
        original_tests = {path: _hash_file(baseline_dir / path)
                          for path in original_test_paths(baseline_dir, repository_paths(baseline_dir))}
    if changed_original_tests(baseline_dir.resolve(), original_tests):
        raise BaselineUnclean("pinned original test snapshot is unavailable")
    captures = capture_paths(run)
    if captures and (delivered := _public_green_delivery(captures[-1])) is not None:
        receipt_id, retained_capture = delivered
        capture = captures[-1]
        files = export_capture(run, capture)
        if protect_tests == "all" and changed_capture_tests(files, original_tests):
            raise CaptureError("public green delivery changed protected original tests")
        names = [None, *(path.name for path in captures)]
        index = next((number for number, name in enumerate(names) if name == retained_capture), None)
        if index is None or index == len(captures):
            raise CaptureError("public green delivery is missing its retained capture")
        unscored = "public check receipt selected the delivered capture"
        # One rule: the retained green capture is picked by select_delivery like any other.
        revision, code = select_delivery(
            [_Candidate(number, name, green=name == retained_capture, files={} if name is None else {"x": None})
             for number, name in enumerate(names)], "accepted")
        if revision != retained_capture or code != "last_green":
            raise CaptureError("public green delivery is missing its retained capture")
        return index, files, {
            "chosen": index, "last_capture": len(captures), "reason": "last full public check passed",
            "delivery": code, "receipt_id": receipt_id,
            "candidates": [_Candidate(number, name, skipped=unscored).row()
                           for number, name in enumerate(names)],
        }
    candidates = [_Candidate(0, None, files={})]
    for number, path in enumerate(captures, start=1):
        candidate = _Candidate(number, path.name)
        try:
            candidate.files = export_capture(run, path)
        except (OSError, ValueError) as error:
            candidate.export_error = str(error) or type(error).__name__
        if (protect_tests == "all" and candidate.files is not None
                and (changed := changed_capture_tests(candidate.files, original_tests))):
            candidate.skipped = "original tests changed: " + ", ".join(changed)
        candidates.append(candidate)
    try:
        discovery = load_pytest_discovery(baseline_dir, inspect_source=True)
    except ValueError:
        # Unusable discovery configuration cannot exempt new paths from product scoring.
        discovery = None
    with tempfile.TemporaryDirectory(prefix=".best-checkpoint-", dir=run) as scratch_name:
        scratch = Path(scratch_name)
        baseline_changed = _baseline_python(baseline_dir)
        baseline_python_paths = set(baseline_changed)
        # Without a test runner the score is binary (clean or not) and ties go to the newest capture,
        # so the newest clean capture wins: score the baseline, then captures newest first, and stop
        # at the first clean one. A hanging import costs one IMPORT_TIMEOUT_S per capture scored, so
        # the walk also stops once SCORE_BUDGET_S is spent; unscored captures are reported as skipped.
        # The baseline (checkpoint 0) is scored last and only when no capture came out clean: it is
        # chosen only then, and skipping it saves one import walk on every ordinary run.
        newest_first = list(reversed(candidates[1:]))
        order = [*newest_first, candidates[0]] if test_runner is None else [candidates[0], *newest_first]
        deadline = time.monotonic() + SCORE_BUDGET_S
        starter_error = None
        selection = None
        found_clean_capture = False
        for candidate in order:
            if candidate.files is None or candidate.skipped:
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
                graded = {path: raw for path, raw in candidate.files.items() if path not in original_tests}
                _materialize(baseline_dir, graded, tree)
            except CaptureError as error:
                candidate.export_error = str(error)
                continue
            if candidate.index == 0:
                changed = baseline_changed
            else:
                # Exempt a new custom-named test using its own source and immutable baseline rules.
                changed = [path for path, source in graded.items()
                           if (source is None or discovery is None or not discovery.matches_path(path)
                               or _is_test_path(path) or Path(path).as_posix() in baseline_python_paths
                               or not discovery.matches_source(path, source))]
            try:
                candidate.parse_error, candidate.import_error = _score(tree, changed, package_roots)
                if (candidate.clean and test_runner is not None
                        and not changed_original_tests(tree.resolve(), original_tests)):
                    passing = (test_runner.run(tree, True)
                               if starter_error and isinstance(test_runner, PinnedChecks) else test_runner(tree))
                    if passing is None:
                        candidate.skipped = "checkpoint checks unavailable"
                    elif passing == UNSCORABLE:
                        # Tests never executed: no evidence, never an executed 0/N. The baseline
                        # then contributes no retained passes.
                        candidate.unscorable = True
                        if candidate.index == 0:
                            baseline_passing = frozenset()
                            candidate.tests_kept = 0
                    else:
                        if starter_error and candidate.edited:
                            # Identical test files can collect different parameters on each edit.
                            nodes = passing.selection if isinstance(passing, PytestPasses) else None
                            if (not nodes or (selection is not None and selection != nodes)
                                    or any(node.partition("::")[0] not in original_tests for node in nodes)):
                                raise BaselineUnclean(starter_error)
                            selection = nodes
                        if candidate.index == 0:
                            baseline_passing = passing
                        candidate.tests_kept = len(passing & baseline_passing)
                        candidate.originals_passed = sum(
                            node.partition("::")[0] in original_tests for node in passing)
                        candidate.new_tests_passed = len(passing) - candidate.originals_passed
            finally:
                shutil.rmtree(tree, ignore_errors=True)
            found_clean_capture = found_clean_capture or (candidate.index > 0 and candidate.clean)
            if (candidate.index == 0 and test_runner is not None and candidate.tests_kept is None
                    and not candidate.unscorable):
                failure = candidate.parse_error or candidate.import_error
                if (protect_tests != "all" or not original_tests or not isinstance(test_runner, PinnedChecks)
                        or not (candidate.parse_error or isinstance(failure, _ModuleImportError))):
                    raise BaselineUnclean(failure or candidate.skipped or "baseline unusable")
                starter_error = failure
                # A broken starter can be the repair target. Its tests did not run, so
                # compare the edits without crediting any retained baseline passes.
                candidate.unscorable = True
                baseline_passing = frozenset()
        if starter_error:
            # Do not displace a newer unscored edit, or compare two partial repairs.
            for edit in reversed(candidates[1:]):
                if edit.export_error:
                    raise BaselineUnclean(starter_error)
                if not edit.edited:
                    continue
                if not selection or edit.tests_kept is None:
                    raise BaselineUnclean(starter_error)
                if edit.originals_passed == len(selection):
                    break
            else:
                raise BaselineUnclean(starter_error)
        elif (test_runner is not None or not found_clean_capture) and not candidates[0].clean:
            raise BaselineUnclean(candidates[0].parse_error or candidates[0].import_error or "baseline unusable")
    revision, code = select_delivery(candidates, "accepted")
    best = next(c for c in candidates if c.revision == revision)
    report: dict[str, object] = {
        "chosen": best.index,
        "last_capture": candidates[-1].index,
        "reason": _reason(best, candidates, test_runner is not None),
        "delivery": code,
        "candidates": [c.row() for c in candidates],
    }
    return best.index, dict(best.files or {}), report


def write_report(run: Path, report: Mapping[str, object]) -> None:
    _write_json_atomic(run / REPORT_NAME, dict(report))


def summary_line(report: Mapping[str, object]) -> str:
    chosen = report["chosen"]
    target = "baseline" if chosen == 0 else f"capture {chosen}"
    return f"best checkpoint: delivering {target} of {report['last_capture']} ({report['reason']})"
