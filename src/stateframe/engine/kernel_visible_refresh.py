"""Refresh task-visible checks and route current failures to their product owners."""
from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import lzma
import os
import re
from pathlib import Path
from textwrap import dedent
import zlib

from kernel_gate_switches import VISIBLE_REFRESH_ENV as MODE_ENV
from kernel_gate_switches import visible_refresh_enabled as enabled

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_FAILURE_LINE = re.compile(r"^\s*(?:FAILED|ERROR)\s+([^\s]+)", re.MULTILINE)
_ABSOLUTE_TEMP_PATH = re.compile(
    r"(?<![\w])/(?:private/)?(?:tmp|var/tmp|var/folders)/[^\s\"'<>()[\]{};,]*"
    r"|(?<![\w])[A-Za-z]:[\\/](?:Users[\\/][^\\/]+[\\/](?:AppData[\\/]Local[\\/])?Temp|Temp)"
    r"[\\/][^\s\"'<>()[\]{};,]*",
    re.IGNORECASE,
)
_PYTEST_TIMING_HEADER = re.compile(
    r"^\s*={3,}\s*slowest\s+\d+\s+durations?\s*={3,}\s*$", re.IGNORECASE)
_PYTEST_TIMING_ROW = re.compile(
    r"^\s*\d+(?:\.\d+)?s\s+(?:setup|call|teardown)\b.*$", re.IGNORECASE)
_PYTEST_TIMING_FOOTER = re.compile(
    r"^\s*\(\d+ durations? < [\d.]+s hidden\b", re.IGNORECASE)
_PYTEST_STATUS_LINE = re.compile(r"\b(?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
_PYTEST_DURATION = re.compile(r"\s+in\s+\d+(?:\.\d+)?s\b", re.IGNORECASE)
_PYTEST_REPORT = re.compile(r"\b(?:pytest|\d+\s+(?:passed|failed|errors?|skipped|warnings?|xfailed|xpassed))\b",
                            re.IGNORECASE)
_DURATION_SUFFIX = re.compile(r"\s+\d+(?:\.\d+)?s\s*$", re.IGNORECASE)
_FAILURE_HEADER = re.compile(r"^\s*_+\s+(.+?)\s+_+\s*$", re.MULTILINE)
_ASSERTION = re.compile(r"\bassert\s+(.+?)\s*(==|!=)\s*(.+?)\s*$")
_ASSERTION_ERROR = re.compile(
    r"AssertionError:\s*(?:assert\s+)?(.+?)\s*(==|!=)\s*(.+?)\s*$"
)
_COMPACT_RECEIPT = re.compile(
    r"CHECK_FAILURE_SUMMARY execution_id=\S+ status=(?P<status>\w+)(?P<fields>[^\n]*)"
)
_COMPACT_ASSERTION_CONTEXT = re.compile(
    r"\bassertion_context="
    r"(?P<literal>(?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"))"
    r"(?=\s+runner_tail=)"
)
_ASSERTION_SOURCE = re.compile(r"^>[ \t]+(.+)$", re.MULTILINE)
_PYTHON_FRAME = re.compile(
    r"File\s+[\"'](?P<path>[^\"']+)[\"']\s*,\s*line\s+(?P<line>\d+)"
)
_PYTEST_FRAME = re.compile(
    r"^\s*(?:E\s+|>\s*)?(?P<path>(?:[A-Za-z]:)?[^\s<>]+\.py):(?P<line>\d+)(?::|\s|$)",
    re.MULTILINE,
)
_IGNORED_FRAME_DIRS = frozenset({
    "test", "tests", "visible_tests", "__pycache__", ".venv", "venv", "env",
    "site-packages", "dist-packages",
})


@dataclass(frozen=True)
class ProductFrame:
    path: str
    line: int


@dataclass(frozen=True)
class VisibleFailure:
    test_id: str
    owner: ProductFrame | None
    observed: str
    expected: str

    @property
    def cue(self) -> str:
        owner = (f"{self.owner.path}:{self.owner.line}" if self.owner is not None
                 else "unresolved in the product traceback")
        return (
            f"Visible test {self.test_id} failed. Observed {self.observed}; "
            f"expected {self.expected}. Product owner: {owner}. "
            "Repair this product behavior, then rerun the visible checks."
        )

    @property
    def identity(self) -> str:
        payload = {
            "test_id": self.test_id,
            "owner": self.owner.path if self.owner is not None else None,
            "line": self.owner.line if self.owner is not None else None,
            "observed": self.observed,
            "expected": self.expected,
        }
        return hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass(frozen=True)
class VisibleRefreshResult:
    status: str
    candidate: str | None
    selectors: tuple[str, ...] = ()
    observation: str = ""
    failure: VisibleFailure | None = None
    reason: str | None = None

    @property
    def cue(self) -> str | None:
        return self.failure.cue if self.failure is not None else None

    def to_dict(self) -> dict[str, object]:
        failure = self.failure
        return {
            "status": self.status,
            "candidate": self.candidate,
            "selectors": list(self.selectors),
            "test_id": failure.test_id if failure is not None else None,
            "owner": (f"{failure.owner.path}:{failure.owner.line}"
                      if failure is not None and failure.owner is not None else None),
            "observed": failure.observed if failure is not None else None,
            "expected": failure.expected if failure is not None else None,
            "reason": self.reason,
        }


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _selectors(runtime: object) -> tuple[str, ...]:
    getter = getattr(runtime, "required_public_selectors", None)
    if callable(getter):
        values = getter()
    else:
        values = getattr(getattr(runtime, "owner", None), "f2p_ids", ())
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        return ()
    return tuple(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def _same_check_harness(runtime: object, check: Mapping) -> bool:
    """A source-only revision cannot establish the freshness of editable tests."""
    task = getattr(getattr(runtime, "owner", None), "task_row", {})
    if isinstance(task, Mapping) and task.get("protect_tests") == "all":
        return True
    execution = check.get("execution_id")
    harness = _test_harness_revision(runtime)
    if not execution or not harness:
        return False
    for receipt in reversed(getattr(runtime, "test_receipts", ())):
        if not isinstance(receipt, Mapping) or execution not in (receipt.get("execution_ids") or ()):
            continue
        binding = receipt.get("after_binding")
        return (receipt.get("binding_stable") is True and isinstance(binding, Mapping)
                and binding.get("test_harness_revision") == harness)
    return False


def _current_required_failure(runtime: object, selectors: tuple[str, ...],
                              receipts: Mapping, latest: Mapping) -> Mapping:
    """Keep a current configured failure in view after an unrelated public check."""
    from kernel_check_receipts import current_wire_revision

    def overlaps(first: str, second: str) -> bool:
        return first == second or first.startswith(second + "::") or second.startswith(first + "::")

    latest_scope = latest.get("selector_scope", ())
    if not selectors or any(overlaps(s, r) for s in latest_scope for r in selectors):
        return latest
    revision = current_wire_revision(runtime)
    if revision == "UNKNOWN" or latest.get("revision") != revision:
        return latest
    superseded: set[str] = set()
    for row in reversed(tuple(receipts.values())):
        if row.get("revision") != revision:
            continue
        scope = row.get("selector_scope")
        if not isinstance(scope, (tuple, list)) or not all(isinstance(s, str) and s for s in scope):
            continue
        affected = {r for r in selectors if any(overlaps(s, r) for s in scope)}
        if not affected:
            continue
        # A mixed or broader failure may have come from an unrelated case. It
        # supersedes old evidence but cannot identify a required failure.
        if (affected.isdisjoint(superseded) and row.get("outcome") == "BEHAVIOR_FAIL"
                and row.get("reached_observation") is True and row.get("exit_code") == 1
                and row.get("status") == "FAIL" and row.get("capture_complete") is True
                and all(any(s == r or s.startswith(r + "::") for r in affected) for s in scope)
                and _same_check_harness(runtime, row)):
            return row
        superseded.update(affected)
    return latest


def public_check_evidence(runtime: object, *, prefer_required_failure: bool = False,
                          ) -> tuple[tuple[str, ...], Mapping[str, object] | None]:
    """Return the materialized public selectors and their latest executed check."""
    from kernel_public_evidence import public_check_files

    owner = getattr(runtime, "owner", None)
    root = getattr(owner, "root", None)
    if root is None:
        return (), None
    selectors = _selectors(runtime)
    row = getattr(owner, "task_row", None)
    row = row if isinstance(row, Mapping) else {}
    paths = tuple(public_check_files(Path(root), [
        *selectors, *row.get("public_check_paths", ()), *row.get("declared_check_files", ()),
        *row.get("public_tests", ()),
    ]))
    receipts = getattr(runtime, "_check_output_receipts", {})
    for check in reversed(tuple(receipts.values())):
        if (type(check.get("exit_code")) is int
                and any(selector in selectors or selector.split("::", 1)[0] in paths
                        for selector in check.get("selector_scope", ()))):
            if prefer_required_failure:
                check = _current_required_failure(runtime, selectors, receipts, check)
            return paths, check
    return paths, None


def public_check_output(runtime: object, check: Mapping[str, object] | None) -> str:
    """Render the normalized captured streams within a UTF-8 byte limit."""
    if check is None:
        return ""
    from kernel_wire_identity import _public_identity_text
    from kernel_wire_string_hygiene import sanitize_text

    text = check["stdout"] + check["stderr"]
    text = normalize_check_output(text if isinstance(text, str) else str(text))
    text, _ = sanitize_text(_public_identity_text(text, getattr(runtime, "journal", None)))
    output = text.encode()
    limit = 4_096
    clipped = output[-limit:].decode(errors="ignore")
    omitted = len(output) - len(clipped.encode())
    suffix = f"\n[Omitted {omitted} earlier output bytes]\n" if omitted else "\n"
    return f"[Public check output] exit={check['exit_code']}" + suffix + clipped


def normalize_check_output(output: str) -> str:
    """Remove pytest timing noise and replace absolute temporary paths."""
    lines: list[str] = []
    for line in output.splitlines():
        if (_PYTEST_TIMING_HEADER.match(line) or _PYTEST_TIMING_ROW.match(line)
                or _PYTEST_TIMING_FOOTER.match(line)):
            continue
        line = _ABSOLUTE_TEMP_PATH.sub("<TEMP_PATH>", line)
        if _PYTEST_REPORT.search(line):
            line, removed = _PYTEST_DURATION.subn("", line)
            if removed and line.startswith("===") and line.endswith("==="):
                line = f"=== {line.strip('= ')} ==="
        if _PYTEST_STATUS_LINE.search(line):
            line = _DURATION_SUFFIX.sub("", line)
        if not line.strip() and lines and not lines[-1]:
            continue
        lines.append(line)
    normalized = "\n".join(lines)
    if output.endswith(("\n", "\r")) and normalized:
        normalized += "\n"
    return normalized


def intake_check_required(runtime: object) -> bool:
    """Use the same evidence to schedule an intake check on live and replayed turns."""
    paths, check = public_check_evidence(runtime)
    return bool(paths) and check is None


def _intake_journal_events(path: Path) -> list[dict]:
    from kernel_journal_store import open_journal

    events = []
    remaining = 64 * 1024 * 1024
    with open_journal(path, binary=True) as source:
        while remaining > 0:
            line = source.readline(remaining + 1)
            if not line:
                return events
            remaining -= len(line)
            if remaining < 0:
                break
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict) or type(event.get("sequence")) is not int:
                continue
            kind = event.get("kind")
            if kind == "provider_boundary_contract_asserted":
                return events
            if kind in {"test_subprocess_completed", "check_receipt"}:
                events.append(event)
    return []


def _artifact_execution_id(artifact: Mapping[str, object]) -> str | None:
    execution_id = artifact.get("execution_id")
    if isinstance(execution_id, str):
        return execution_id
    # Older profiled pytest artifacts bind the execution in the generated
    # runner program rather than a separate field on the recorder row.
    argv = artifact.get("argv")
    if isinstance(argv, list) and "-c" in argv:
        position = argv.index("-c") + 1
        if position < len(argv) and isinstance(argv[position], str):
            match = re.search(r"^_execution_id = ['\"](check-execution:[0-9a-f]+)['\"]$",
                              argv[position], re.MULTILINE)
            if match is not None:
                return match[1]
    return None


def _intake_artifact(artifacts, execution_id, event_scope, exit_code, claimed):
    matching = [item for item in artifacts.values()
                if item["check"] not in claimed and item["returncode"] == exit_code]
    exact = [item for item in matching if _artifact_execution_id(item) == execution_id]
    if exact:
        return exact[0] if len(exact) == 1 else None
    # For old unprofiled recordings the first invocation of the declared
    # selector before any model action is the intake invocation.
    return next((item for item in matching
                 if _artifact_execution_id(item) is None
                 and isinstance(item.get("argv"), list)
                 and "pytest" in item["argv"]
                 and set(event_scope).issubset(item["argv"])), None)


def _recorded_intake_check_rows(archive: Path, selectors: Sequence[str]) -> tuple[dict, ...]:
    check_dir = archive / "checks"
    try:
        check_paths = sorted(
            (path for path in check_dir.glob("*.json.z") if path.name[:-7].isdecimal()),
            key=lambda path: int(path.name[:-7]),
        )
    except OSError:
        check_paths = []
    artifacts: dict[int, dict] = {}
    for path in check_paths:
        try:
            if path.stat().st_size > 16 * 1024 * 1024:
                continue
            decompressor = zlib.decompressobj()
            raw = decompressor.decompress(path.read_bytes(), 16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024 or not decompressor.eof:
                continue
            item = json.loads(raw)
        except (OSError, ValueError, zlib.error, RecursionError):
            continue
        ordinal = int(path.name[:-7])
        if (isinstance(item, dict) and item.get("check") == ordinal
                and type(item.get("returncode")) is int):
            artifacts[ordinal] = item
    if not artifacts:
        return ()

    from kernel_journal_store import journal_paths

    try:
        event_paths = journal_paths(archive / "worker" / "measurement-runs")
    except OSError:
        event_paths = []
    wanted = set(selectors)
    for event_path in event_paths:
        try:
            first_turn = _intake_journal_events(event_path)
        except (OSError, ValueError, lzma.LZMAError, RecursionError):
            continue
        tests = [event for event in first_turn
                 if event.get("kind") == "test_subprocess_completed"]
        if not tests:
            continue
        receipt_by_execution: dict[str, dict] = {}
        for event in first_turn:
            if event.get("kind") == "check_receipt":
                execution_id = event.get("execution_id")
                if isinstance(execution_id, str):
                    receipt_by_execution[execution_id] = dict(event)

        rows: list[dict] = []
        claimed: set[int] = set()
        for event in tests:
            scope = event.get("selector_scope", event.get("selectors", ()))
            if not isinstance(scope, Sequence) or isinstance(scope, (str, bytes, bytearray)):
                continue
            event_scope = tuple(str(value).strip() for value in scope if str(value).strip())
            if wanted and not wanted.intersection(event_scope):
                continue
            execution_ids = event.get("canonical_check_execution_ids", ())
            if not isinstance(execution_ids, Sequence) or isinstance(
                    execution_ids, (str, bytes, bytearray)):
                continue
            for execution_id in execution_ids:
                if not isinstance(execution_id, str):
                    continue
                receipt = receipt_by_execution.get(execution_id)
                if receipt is None:
                    continue
                artifact = _intake_artifact(
                    artifacts, execution_id, event_scope, event.get("exit_code"), claimed)
                if artifact is None:
                    continue
                claimed.add(artifact["check"])
                rows.append({
                    "artifact": artifact,
                    "event": dict(event),
                    "receipt": receipt,
                })
        if rows:
            return tuple(rows)
    return ()


def replay_intake_check_results(runtime: object, selectors: Sequence[str]) -> bool:
    """Restore archived first-turn check evidence without launching its command."""
    from kernel_tool_tape import replay_mode_active, tape_for_run

    if not selectors or not replay_mode_active():
        return False
    if getattr(runtime, "_replay_intake_check_results_restored", False):
        return True
    try:
        attempts = tape_for_run().path.parent / "attempts"
        archives = sorted((folder for folder in attempts.iterdir()
                           if folder.is_dir() and folder.name.isascii() and folder.name.isdecimal()),
                          key=lambda folder: int(folder.name))
    except (OSError, ValueError):
        return False
    rows = next((rows for archive in archives
                 if (rows := _recorded_intake_check_rows(archive, selectors))), ())
    if not rows:
        return False
    existing = getattr(runtime, "_check_output_receipts", {})
    restored_execution_ids = {
        check.get("execution_id") for check in existing.values()
        if isinstance(check, Mapping) and isinstance(check.get("execution_id"), str)
    } if isinstance(existing, Mapping) else set()
    for row in rows:
        artifact, event, receipt = row["artifact"], row["event"], row["receipt"]
        execution_id = receipt["execution_id"]
        if execution_id in restored_execution_ids:
            continue
        output = str(artifact.get("stdout") or "") + "\n" + str(artifact.get("stderr") or "")
        try:
            runtime.test_observation(
                list(event.get("selectors", selectors)),
                artifact["returncode"],
                dict(event.get("binding", {})),
                observation=output,
                command=artifact.get("argv", ()),
                test_environment=dict(os.environ),
                execution_id=execution_id,
                memory_limit_mechanism=receipt.get("memory_limit_mechanism"),
                cgroup_leaf_pattern=receipt.get("cgroup_leaf_pattern"),
            )
            from kernel_check_truth_adapter import record_native_observation
            record_native_observation(
                runtime,
                execution_id=execution_id,
                selector=receipt.get("selector", ", ".join(event.get("selectors", selectors))),
                selector_scope=receipt.get("selector_scope", event.get("selector_scope", selectors)),
                status=receipt.get("status", "UNKNOWN"),
                stdout=artifact.get("stdout", ""),
                stderr=artifact.get("stderr", ""),
                assertion_context=receipt.get("assertion_context_preview", ""),
                revision=receipt.get("revision"),
                sequence=getattr(getattr(runtime, "owner", None), "current_step", None),
                reached_observation=receipt.get("reached_observation"),
                failure_phase=receipt.get("failure_phase"),
                outcome=receipt.get("outcome"),
                exit_code=artifact["returncode"],
                counts=receipt.get("counts", {}),
                execution_complete=receipt.get("execution_complete"),
                termination_reason=receipt.get("termination_reason"),
                output_truncated=receipt.get("output_truncated", False),
                memory_limit_mechanism=receipt.get("memory_limit_mechanism"),
                cgroup_leaf_pattern=receipt.get("cgroup_leaf_pattern"),
            )
        except (AttributeError, ImportError, TypeError, ValueError):
            return False
    from kernel_execution_policy import run_sandboxed

    restore_checks = getattr(run_sandboxed, "restore_recorded_checks", None)
    if restore_checks is not None:
        restore_checks([row["artifact"] for row in rows])
    setattr(runtime, "_replay_intake_check_results_restored", True)
    return True


def _candidate_revision(runtime: object) -> str | None:
    binding_fn = getattr(runtime, "binding", None)
    binding = binding_fn() if callable(binding_fn) else None
    revision: object = None
    if isinstance(binding, Mapping):
        revision = binding.get("product_revision", binding.get("artifact"))
        if not revision:
            files = binding.get("product_files")
            if isinstance(files, Mapping):
                revision = hashlib.sha256(_canonical(files)).hexdigest()
    if not isinstance(revision, str) or not revision:
        try:
            from kernel_check_receipts import current_wire_revision
            revision = current_wire_revision(runtime)
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            revision = getattr(runtime, "current_revision", None)
    return revision if isinstance(revision, str) and revision not in {"", "UNKNOWN"} else None


def _test_harness_revision(runtime: object) -> str | None:
    binding_fn = getattr(runtime, "binding", None)
    if not callable(binding_fn):
        return None
    try:
        binding = binding_fn()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if not isinstance(binding, Mapping):
        return None
    revision = binding.get("test_harness_revision")
    if isinstance(revision, str) and revision not in {"", "UNKNOWN_HARNESS"}:
        return revision
    files = binding.get("harness_files")
    if isinstance(files, Mapping):
        return hashlib.sha256(_canonical(files)).hexdigest()
    return None


def _cache_key(
        revision: str, selectors: tuple[str, ...],
        test_harness_revision: str | None,
) -> str:
    return hashlib.sha256(_canonical({
        "revision": revision,
        "selectors": selectors,
        "test_harness_revision": test_harness_revision,
    })).hexdigest()


def cached_result(runtime: object) -> VisibleRefreshResult | None:
    """Return a result only for the exact current product revision and check set."""
    if not enabled():
        return None
    selectors = _selectors(runtime)
    revision = _candidate_revision(runtime)
    if revision is None or not selectors:
        return None
    cache = getattr(runtime, "_visible_refresh_results", None)
    if not isinstance(cache, Mapping):
        return None
    result = cache.get(_cache_key(revision, selectors, _test_harness_revision(runtime)))
    return (result if isinstance(result, VisibleRefreshResult)
            and result.status != "UNAVAILABLE" else None)


def _is_test_path(relative: Path) -> bool:
    parts = tuple(part.casefold() for part in relative.parts)
    name = parts[-1] if parts else ""
    return (
        bool(set(parts) & _IGNORED_FRAME_DIRS)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def deepest_product_frame(output: str, repo_root: str | Path) -> ProductFrame | None:
    """Select the deepest traceback frame inside the repo, skipping tests and stdlib."""
    root = Path(repo_root).resolve()
    text = _ANSI.sub("", output)
    matches: list[tuple[int, str, int]] = []
    patterns = (_PYTHON_FRAME, _PYTEST_FRAME)
    for pattern in patterns:
        for match in pattern.finditer(text):
            raw_path = match.group("path")
            line = int(match.group("line"))
            path = Path(raw_path)
            try:
                resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
                relative = resolved.relative_to(root)
            except (OSError, RuntimeError, ValueError):
                continue
            if _is_test_path(relative):
                continue
            matches.append((match.start(), relative.as_posix(), line))
    if not matches:
        return None
    _offset, path, line = max(matches, key=lambda row: row[0])
    return ProductFrame(path, line)


def _first_failure_id(output: str, selectors: tuple[str, ...]) -> str:
    clean = _ANSI.sub("", output)
    match = _FAILURE_LINE.search(clean)
    if match is not None:
        return match.group(1).rstrip(":")
    for header in _FAILURE_HEADER.finditer(clean):
        value = header.group(1).strip()
        if "test" in value.casefold() or "::" in value:
            return value
    return selectors[0] if selectors else "unknown visible test"


def _first_failure_block(output: str) -> str:
    """Limit traceback parsing to pytest's first detailed failure section."""
    clean = _ANSI.sub("", output)
    first = _FAILURE_HEADER.search(clean)
    if first is None:
        return clean
    next_failure = _FAILURE_HEADER.search(clean, first.end())
    summary = re.search(r"(?m)^={3,}\s*short test summary info\s*={3,}", clean)
    ends = [match.start() for match in (next_failure, summary) if match is not None]
    end = min(ends) if ends else len(clean)
    return clean[first.start():end]


def _observed_expected(output: str) -> tuple[str, str]:
    clean = _ANSI.sub("", output)
    lines = clean.splitlines()
    # Pytest includes both the source expression and its evaluated values.
    # Prefer the evaluated form when both appear in the same excerpt.
    for line in lines:
        if not (re.match(r"^\s*E(?:\s|$)", line) or "AssertionError:" in line):
            continue
        assertion = _ASSERTION_ERROR.search(line) or _ASSERTION.search(line)
        if assertion is not None:
            return assertion.group(1).strip(), assertion.group(3).strip()
    for line in lines:
        assertion_error = _ASSERTION_ERROR.search(line)
        if assertion_error is not None:
            return assertion_error.group(1).strip(), assertion_error.group(3).strip()
        assertion = _ASSERTION.search(line)
        if assertion is not None:
            return assertion.group(1).strip(), assertion.group(3).strip()
    return "<not reported>", "<not reported>"


def _failure_diagnostic(
        output: str, selectors: tuple[str, ...], runtime: object | None, revision: str | None,
) -> tuple[str, tuple[str, ...]]:
    receipts = tuple(_COMPACT_RECEIPT.finditer(output))
    if not receipts:
        return output, selectors
    receipt = next((row for row in receipts if row.group("status") == "FAIL"), None)
    if receipt is None:
        receipt = next((row for row in receipts if row.group("status") == "ERROR"), None)
    if receipt is None:
        return "", selectors

    fields = receipt.group("fields")
    selector = re.search(r" selector=(.+?) selector_scope=", fields)
    if selector is not None:
        selectors = (selector.group(1),)
    handle = re.search(r" full_output_handle=(check-receipt:[0-9a-f]{24})$", fields)
    if runtime is not None and revision is not None and handle is not None:
        raw = _current_check_output(runtime, handle.group(1), revision)
        if _FAILURE_LINE.search(raw):
            return raw, selectors

    context = _COMPACT_ASSERTION_CONTEXT.search(fields)
    if context is None:
        return "", selectors
    try:
        return ast.literal_eval(context.group("literal")), selectors
    except (SyntaxError, ValueError):
        return "", selectors


def _current_check_output(runtime: object, handle: str, revision: str) -> str:
    from kernel_check_receipts import MAX_PAGE_CHARS

    # A post-edit run can precede preparation of the next request. Bind the
    # transcript to the checked candidate, independently of prepared_binding.
    stored = getattr(_live_runtime(runtime), "_check_output_receipts", {})
    receipt = stored.get(handle) if isinstance(stored, Mapping) else None
    if not isinstance(receipt, Mapping) or receipt.get("revision") != revision:
        return ""
    stdout = str(receipt.get("stdout") or "")[:MAX_PAGE_CHARS]
    stderr = str(receipt.get("stderr") or "")[:MAX_PAGE_CHARS - len(stdout)]
    return stdout + stderr


def _module_source(root: Path, module: str) -> Path | None:
    if not module or any(not part.isidentifier() for part in module.split(".")):
        return None
    relative = Path(*module.split("."))
    candidates = (root / relative.with_suffix(".py"), root / relative / "__init__.py")
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            continue
        if candidate.is_file() and not _is_test_path(resolved.relative_to(root)):
            return resolved
    return None


def _definition_frame(
        source: Path, root: Path, symbol: str, *, class_name: str | None = None,
) -> ProductFrame | None:
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        relative = source.resolve().relative_to(root).as_posix()
    except (OSError, RuntimeError, SyntaxError, UnicodeError, ValueError):
        return None
    if _is_test_path(Path(relative)):
        return None
    for node in ast.walk(tree):
        if class_name is not None and isinstance(node, ast.ClassDef) and node.name == class_name:
            if symbol == class_name:
                initializer = next((item for item in node.body
                                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                                    and item.name == "__init__"), None)
                return ProductFrame(relative, initializer.lineno if initializer else node.lineno)
            method = next((item for item in node.body
                           if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and item.name == symbol), None)
            if method is not None:
                return ProductFrame(relative, method.lineno)
            return None
    for node in ast.walk(tree):
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == symbol):
            return ProductFrame(relative, node.lineno)
        if isinstance(node, ast.ClassDef) and node.name == symbol:
            initializer = next((item for item in node.body
                                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and item.name == "__init__"), None)
            return ProductFrame(relative, initializer.lineno if initializer else node.lineno)
    return None


def _source_for_import(
        root: Path, source: Path, module: str | None, level: int,
) -> Path | None:
    if not level:
        return _module_source(root, module or "")
    try:
        package = list(source.resolve().relative_to(root).parent.parts)
    except (OSError, RuntimeError, ValueError):
        return None
    base = package[:max(0, len(package) - level + 1)]
    parts = base + (module.split(".") if module else [])
    return _module_source(root, ".".join(parts))


def _resolve_reexport(
        root: Path, source: Path, symbol: str,
        visited: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[Path, str]:
    """Follow simple from-module package re-exports."""
    key = (str(source), symbol)
    if key in visited:
        return source, symbol
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, SyntaxError, UnicodeError):
        return source, symbol
    if any(isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
           and node.name == symbol for node in tree.body):
        return source, symbol
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        for alias in node.names:
            exported_name = alias.asname or alias.name
            if exported_name != symbol or alias.name == "*":
                continue
            target = _source_for_import(root, source, node.module, node.level)
            if target is not None:
                return _resolve_reexport(
                    root, target, alias.name, visited | {key})
    return source, symbol


def _action_before_state_assertion(
        function: ast.FunctionDef | ast.AsyncFunctionDef, failure_line: int | None,
) -> ast.Call | None:
    """Find the preceding action when the assertion reads the same object's state."""
    if failure_line is None:
        return None
    for action, assertion in zip(function.body, function.body[1:]):
        if not assertion.lineno <= failure_line <= assertion.end_lineno:
            continue
        if not (isinstance(assertion, ast.Assert)
                or (isinstance(assertion, ast.Expr) and isinstance(assertion.value, ast.Call)
                    and isinstance(assertion.value.func, ast.Attribute)
                    and assertion.value.func.attr.startswith("assert"))):
            return None
        if not (isinstance(action, ast.Expr) and isinstance(action.value, ast.Call)
                and isinstance(action.value.func, ast.Attribute)):
            return None
        receiver = _attribute_path(action.value.func.value)
        if receiver and any(
                isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and _attribute_path(node.value.func.value) == receiver
                for node in ast.walk(assertion)):
            return action.value
    return None


def _external_test_owner(test_name: str, output: str, root: Path) -> ProductFrame | None:
    """Use pytest's source excerpt without opening an external test path."""
    lines = _ANSI.sub("", output).splitlines()
    definition = re.compile(r"^\s+(?:async )?def " + re.escape(test_name) + r"\(")
    start = next((index for index, line in enumerate(lines) if definition.match(line)), None)
    if start is None:
        return None
    source_lines = []
    failure_line = None
    for line in lines[start:]:
        if line.startswith(">"):
            failure_line = len(source_lines) + 1
            line = " " + line[1:]
        elif line and (not line[0].isspace() or line.lstrip().startswith("E ")):
            break
        source_lines.append(line)
    try:
        function = ast.parse(dedent("\n".join(source_lines))).body[0]
    except (SyntaxError, IndexError, ValueError):
        return None
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    action = _action_before_state_assertion(function, failure_line)
    if action is None:
        return None
    return _unique_product_method(root, action.func.attr)


def _unique_product_method(root: Path, name: str) -> ProductFrame | None:
    """Resolve an untyped test receiver only when the workspace has one definition."""
    match = None
    entries = 0
    remaining_bytes = 16 * 1024 * 1024
    for directory, subdirs, files in os.walk(root):
        entries += len(subdirs) + len(files)
        if entries > 20_000:
            return None
        subdirs[:] = [part for part in subdirs if not part.startswith(".")
                      and part not in _IGNORED_FRAME_DIRS | {"node_modules"}]
        for filename in files:
            source = Path(directory) / filename
            relative = source.relative_to(root)
            if source.suffix != ".py" or _is_test_path(relative) or source.is_symlink():
                continue
            try:
                if not source.is_file():
                    continue
                with source.open("rb") as stream:
                    data = stream.read(remaining_bytes + 1)
                remaining_bytes -= len(data)
                if remaining_bytes < 0:
                    return None
                if name.encode() not in data:
                    continue
                tree = ast.parse(data)
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                for method in node.body:
                    if (isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and method.name == name):
                        if match is not None:
                            return None
                        match = ProductFrame(relative.as_posix(), method.lineno)
    return match


def _product_owner_from_test(
        test_id: str, output: str, repo_root: str | Path,
) -> ProductFrame | None:
    """Resolve a called product method when an assertion traceback ends in tests."""
    root = Path(repo_root).resolve()
    node_id = test_id.split("::")
    if len(node_id) < 2:
        return None
    test_name = node_id[-1].split("[", 1)[0]
    test_path = Path(node_id[0])
    try:
        test_source = (test_path if test_path.is_absolute() else root / test_path).resolve()
        if not test_source.is_relative_to(root):
            return _external_test_owner(test_name, output, root)
        test_relative = test_source.relative_to(root)
        if test_source.suffix != ".py" or not _is_test_path(test_relative):
            return None
        tree = ast.parse(test_source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _external_test_owner(test_name, output, root)
    except (OSError, RuntimeError, SyntaxError, UnicodeError, ValueError):
        return None

    test_function = next((item for item in ast.walk(tree)
                          if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and item.name == test_name), None)
    if test_function is None:
        return None

    imports: dict[str, tuple[Path, str | None]] = {}
    package = list(test_relative.parent.parts)
    for item in ast.walk(tree):
        if isinstance(item, ast.ImportFrom):
            module_parts = item.module.split(".") if item.module else []
            if item.level:
                base = package[:max(0, len(package) - item.level + 1)]
                module_parts = base + module_parts
            source = _module_source(root, ".".join(module_parts))
            if source is not None:
                for alias in item.names:
                    if alias.name != "*":
                        target, symbol = _resolve_reexport(root, source, alias.name)
                        imports[alias.asname or alias.name] = (target, symbol)
        elif isinstance(item, ast.Import):
            for alias in item.names:
                source = _module_source(root, alias.name)
                if source is not None:
                    imports[alias.asname or alias.name.split(".", 1)[0]] = (source, None)

    object_types: dict[str, tuple[Path, str]] = {}

    def assignment_type(target_name: str, value: ast.AST) -> None:
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
            return
        imported = imports.get(value.func.id)
        if imported is not None and imported[1] is not None:
            object_types[target_name] = (imported[0], imported[1])

    def collect_instance_types(function: ast.AST) -> None:
        for item in ast.walk(function):
            targets = []
            if isinstance(item, ast.Assign):
                targets = item.targets
            elif isinstance(item, ast.AnnAssign):
                targets = [item.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    assignment_type(target.id, item.value)
                elif (isinstance(target, ast.Attribute)
                      and isinstance(target.value, ast.Name)
                      and target.value.id == "self"):
                    assignment_type(f"self.{target.attr}", item.value)

    collect_instance_types(test_function)
    test_class = next(
        (item for item in tree.body
         if isinstance(item, ast.ClassDef) and test_function in item.body),
        None,
    )
    if test_class is not None:
        setup = next(
            (item for item in test_class.body
             if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
             and item.name in {"setUp", "asyncSetUp"}),
            None,
        )
        if setup is not None:
            collect_instance_types(setup)

    # A pytest fixture parameter can provide the same product object without an
    # assignment in the test body. Resolve simple fixture returns from this file.
    for argument in test_function.args.args:
        if argument.arg in object_types:
            continue
        fixture = next((item for item in ast.walk(tree)
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == argument.arg), None)
        if fixture is None:
            continue
        for item in ast.walk(fixture):
            if isinstance(item, (ast.Return, ast.Assign, ast.AnnAssign)):
                value = item.value
                if isinstance(item, ast.Assign):
                    value = item.value
                assignment_type(argument.arg, value)
                if argument.arg in object_types:
                    break

    def test_failure_line() -> int | None:
        for pattern in (_PYTHON_FRAME, _PYTEST_FRAME):
            for match in pattern.finditer(_ANSI.sub("", output)):
                try:
                    path = Path(match.group("path"))
                    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
                    if resolved == test_source:
                        return int(match.group("line"))
                except (OSError, RuntimeError, ValueError):
                    continue
        return None

    failure_line = test_failure_line()
    action = _action_before_state_assertion(test_function, failure_line)
    calls = sorted((item for item in ast.walk(test_function) if isinstance(item, ast.Call)),
                   key=lambda item: (item.lineno, item.col_offset))
    candidates: list[tuple[int, ProductFrame]] = []
    for call in calls:
        if failure_line is not None and call.lineno > failure_line:
            continue
        target = call.func
        frame = None
        if isinstance(target, ast.Name):
            imported = imports.get(target.id)
            if imported is not None:
                source, symbol = imported
                if symbol is not None:
                    frame = _definition_frame(source, root, symbol)
        elif isinstance(target, ast.Attribute):
            base = _attribute_path(target.value)
            if base in object_types:
                source, class_name = object_types[base]
                frame = _definition_frame(source, root, target.attr, class_name=class_name)
            elif base in imports and imports[base][1] is None:
                frame = _definition_frame(imports[base][0], root, target.attr)
        if frame is not None:
            if call is action:
                return frame
            candidates.append((call.lineno, frame))
    if candidates:
        return max(candidates, key=lambda row: row[0])[1]

    # If the assertion only reads a product property, resolve that property on
    # the known instance type as a final source-based fallback.
    for item in ast.walk(test_function):
        if not isinstance(item, ast.Attribute):
            continue
        if failure_line is not None and item.lineno > failure_line:
            continue
        base = _attribute_path(item.value)
        if base in object_types:
            source, class_name = object_types[base]
            frame = _definition_frame(source, root, item.attr, class_name=class_name)
            if frame is not None:
                return frame
    return None


def _attribute_path(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def failure_from_output(
        output: str, *, repo_root: str | Path, selectors: tuple[str, ...] = (),
) -> VisibleFailure:
    """Extract one concrete pytest failure and its deepest product owner frame."""
    failure, _assertion = _failure_details(output, repo_root, selectors)
    return failure


def _failure_details(
        output: str, repo_root: str | Path, selectors: tuple[str, ...],
        runtime: object | None = None, revision: str | None = None,
) -> tuple[VisibleFailure, str | None]:
    diagnostic, selectors = _failure_diagnostic(output, selectors, runtime, revision)
    failure_block = _first_failure_block(diagnostic)
    observed, expected = _observed_expected(failure_block)
    test_id = _first_failure_id(diagnostic, selectors)
    owner = deepest_product_frame(failure_block, repo_root)
    if owner is None:
        owner = _product_owner_from_test(test_id, failure_block, repo_root)
    if runtime is not None:
        from kernel_wire_identity import public_wire_text

        journal = getattr(runtime, "journal", None)
        test_id = public_wire_text(test_id, journal)
        observed = public_wire_text(observed, journal)
        expected = public_wire_text(expected, journal)
    assertion = _ASSERTION_SOURCE.search(failure_block)
    return (VisibleFailure(test_id, owner, observed, expected),
            assertion.group(1).strip() if assertion is not None else None)


def _fallback_runner(runtime: object):
    owner = getattr(runtime, "owner", None)
    root_value = getattr(owner, "root", None)
    task_row = getattr(owner, "task_row", {})
    row = task_row if isinstance(task_row, Mapping) else {}
    fn_value = getattr(owner, "fn", None)
    if not isinstance(fn_value, str) or not fn_value.strip():
        fn_value = row.get("fn", row.get("function", row.get("task_id")))
    if not isinstance(root_value, (str, Path)) or not isinstance(fn_value, str) or not fn_value.strip():
        raise RuntimeError("task test runner context is unavailable")
    rel = getattr(owner, "rel", None)
    if not isinstance(rel, str) or not rel:
        candidate_rel = row.get("rel")
        rel = candidate_rel if isinstance(candidate_rel, str) else None

    def run(selectors: Sequence[str]) -> Mapping[str, object]:
        from kernel_check_truth_adapter import automatic_result_identity, receipt_ids
        from probes.react_repair import run_tests_for_selectors

        previous_ids = receipt_ids(runtime)
        observation, codes = run_tests_for_selectors(
            Path(root_value), fn_value, tuple(selectors), rel, row=row)
        exit_code = (0 if codes and all(code == 0 for code in codes)
                     else 1 if any(code == 1 for code in codes)
                     else next((code for code in codes if code != 0), 5))
        return {
            "observation": observation,
            "exit_code": exit_code,
            "exit_codes": tuple(codes),
            "target": ", ".join(selectors),
            **automatic_result_identity(runtime, previous_ids),
        }

    return run


def _restore(runtime: object, name: str, previous: object, missing: object) -> None:
    if previous is missing:
        try:
            delattr(runtime, name)
        except AttributeError:
            pass
    else:
        setattr(runtime, name, previous)


def _run_check(
        runtime: object, selectors: tuple[str, ...], revision: str,
        edit_receipt: Mapping[str, object] | None,
) -> tuple[int | None, str, bool]:
    runner = getattr(runtime, "auto_verify_runner", None)
    if not callable(runner):
        runner = getattr(runtime, "_visible_refresh_runner", None)
    if not callable(runner):
        runner = _fallback_runner(runtime)

    execute = getattr(runtime, "_run_auto_verify", None)
    if not callable(execute):
        result = runner(selectors)
        if not isinstance(result, Mapping) or result.get("dispatch") is False:
            return None, "", False
        exit_code = result.get("exit_code")
        observation = result.get("observation", result.get("detail", ""))
        return (exit_code if type(exit_code) is int else None,
                observation if isinstance(observation, str) else "", True)

    if bool(getattr(runtime, "_auto_verify_running", False)):
        return None, "", False

    missing = object()
    old_mode = getattr(runtime, "auto_verify_mode", missing)
    old_runner = getattr(runtime, "auto_verify_runner", missing)
    old_delivery = getattr(runtime, "_auto_verify_delivery", missing)
    old_pending_id = getattr(runtime, "_auto_verify_pending_edit_id", missing)
    result_box: dict[str, object] = {}

    def capture_result(names: Sequence[str]) -> Mapping[str, object]:
        result = runner(names)
        if isinstance(result, Mapping):
            result_box.update(result)
            return result
        return {}

    try:
        runtime.auto_verify_mode = "on"
        runtime.auto_verify_runner = capture_result
        runtime._auto_verify_delivery = None
        receipt_id = (edit_receipt.get("receipt_id") if edit_receipt is not None else None)
        runtime._auto_verify_pending_edit_id = (
            receipt_id if isinstance(receipt_id, str) and receipt_id
            else "visible-refresh:" + revision[:24])
        current_receipt = (dict(edit_receipt) if edit_receipt is not None else {
            "kind": "edit", "result_class": "APPLIED",
            "receipt_id": runtime._auto_verify_pending_edit_id,
        })
        execute(current_receipt, expected_selectors=selectors)
        if result_box.get("dispatch") is False:
            return None, "", False
        delivery = getattr(runtime, "_auto_verify_delivery", None)
        observation = ""
        if isinstance(delivery, Mapping) and isinstance(delivery.get("content"), str):
            observation = str(delivery["content"])
        if not observation:
            result_observation = result_box.get("observation", result_box.get("detail", ""))
            observation = result_observation if isinstance(result_observation, str) else ""
        receipt_rows = getattr(runtime, "test_receipts", ())
        exit_code: int | None = None
        complete_scope = True
        if isinstance(receipt_rows, Sequence) and not isinstance(receipt_rows, (str, bytes)):
            delivery_receipt_id = (delivery.get("receipt_id")
                                   if isinstance(delivery, Mapping) else None)
            matching = (next((row for row in reversed(receipt_rows)
                              if isinstance(row, Mapping)
                              and row.get("receipt_id") == delivery_receipt_id), None)
                        if isinstance(delivery_receipt_id, str) and delivery_receipt_id
                        else None)
            if matching is not None:
                code = matching.get("exit_code")
                if type(code) is int:
                    exit_code = code
                observed_selectors = matching.get("selector_scope", matching.get("selectors", ()))
                if isinstance(observed_selectors, Sequence) and not isinstance(
                        observed_selectors, (str, bytes, bytearray)):
                    complete_scope = set(map(str, selectors)) <= set(map(str, observed_selectors))
        if exit_code is None:
            raw_code = result_box.get("exit_code")
            exit_code = raw_code if type(raw_code) is int else None
        if getattr(getattr(runtime, "owner", None), "last_test_scope_complete", None) is False:
            complete_scope = False
        return exit_code, observation, complete_scope
    finally:
        _restore(runtime, "auto_verify_mode", old_mode, missing)
        _restore(runtime, "auto_verify_runner", old_runner, missing)
        _restore(runtime, "_auto_verify_delivery", old_delivery, missing)
        _restore(runtime, "_auto_verify_pending_edit_id", old_pending_id, missing)


def _revision_in_binding(binding: object) -> str | None:
    if not isinstance(binding, Mapping):
        return None
    value = binding.get("product_revision", binding.get("artifact"))
    return value if isinstance(value, str) and value else None


def _last_check_changed_candidate(runtime: object, revision: str, selectors: tuple[str, ...]) -> bool:
    """A check that changed this very candidate cannot certify it by automatic repetition."""
    receipts = getattr(runtime, "test_receipts", ())
    if not isinstance(receipts, (list, tuple)) or not receipts:
        return False
    receipt = receipts[-1]
    if not isinstance(receipt, Mapping) or receipt.get("binding_stable") is not False:
        return False
    before = _revision_in_binding(receipt.get("binding"))
    after = receipt.get("after_binding")
    scope = receipt.get("selector_scope")
    harness = _test_harness_revision(runtime)
    return bool(
        before and before != revision and _revision_in_binding(after) == revision
        and harness and after.get("test_harness_revision") == harness
        and isinstance(scope, (list, tuple)) and scope
        and all(isinstance(selector, str) and selector in selectors for selector in scope))


def _reuse_edit_check(
        runtime: object, receipt: Mapping[str, object], revision: str,
        selectors: tuple[str, ...],
) -> VisibleRefreshResult | None:
    """Reuse the just-finished host auto-check when it already covered this edit."""
    delivery = getattr(runtime, "_auto_verify_delivery", None)
    edit_id = receipt.get("receipt_id")
    if (not isinstance(delivery, Mapping)
            or delivery.get("edit_receipt_id") != edit_id
            or not isinstance(delivery.get("content"), str)):
        return None
    rows = getattr(runtime, "test_receipts", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return None
    observed = set(selectors)
    check = None
    for row in reversed(rows):
        if not isinstance(row, Mapping) or _revision_in_binding(row.get("after_binding")) != revision:
            continue
        check_scope = row.get("selector_scope", row.get("selectors", ()))
        if (not isinstance(check_scope, Sequence)
                or isinstance(check_scope, (str, bytes, bytearray))):
            continue
        if observed <= set(map(str, check_scope)):
            check = row
            break
    if check is None:
        return None
    exit_code = check.get("exit_code")
    if type(exit_code) is not int:
        return None
    output = str(delivery["content"])
    return _completed_check(runtime, revision, selectors, exit_code, output)


def _completed_check(runtime: object, revision: str, selectors: tuple[str, ...],
                     exit_code: int, output: str) -> VisibleRefreshResult:
    if exit_code == 0:
        result = VisibleRefreshResult("PASS", revision, selectors, output)
    elif exit_code == 1 or (exit_code == 2 and re.search(r"(?m)^\s*(?:FAILED|ERROR)\s+", output)):
        failure, assertion = _failure_details(
            output, runtime.owner.root, selectors, runtime, revision)
        result = VisibleRefreshResult("FAIL", revision, selectors, output, failure)
        _queue_failure(runtime, failure, revision, assertion)
    else:
        result = VisibleRefreshResult(
            "UNAVAILABLE", revision, selectors, output,
            reason=f"visible check returned non-test exit code {exit_code}")
    return result


def remember_intake_check(runtime: object, selectors: Sequence[str], output: str,
                          receipts: Sequence[Mapping[str, object]]) -> None:
    """Seed the ordinary refresh cache only from this intake's bound completions."""
    names = tuple(selectors)
    if not enabled() or not names or not receipts or not isinstance(output, str):
        return
    revision = _candidate_revision(runtime)
    harness = _test_harness_revision(runtime)
    if not revision or not harness:
        return
    covered = set()
    failed = False
    for receipt in receipts:
        if not isinstance(receipt, Mapping) or receipt.get("binding_stable") is not True:
            return
        binding = receipt.get("after_binding")
        if (_revision_in_binding(binding) != revision
                or binding.get("test_harness_revision") != harness):
            return
        scope = receipt.get("selector_scope")
        code = receipt.get("exit_code")
        if (not isinstance(scope, (tuple, list)) or not all(isinstance(name, str) for name in scope)
                or type(code) is not int or code not in {0, 1}):
            return
        covered.update(scope)
        failed = failed or code == 1
    if covered == set(names):
        result = _completed_check(runtime, revision, names, int(failed), output)
        _store_result(runtime, _cache_key(revision, names, harness), result)


def _live_runtime(runtime: object) -> object:
    """Resolve a detached request runtime to its active live runtime when shared."""
    try:
        from kernel_pilot import ACTIVE_RUNTIME
        active = ACTIVE_RUNTIME.get()
    except (ImportError, AttributeError, RuntimeError):
        active = None
    if (active is not None and active is not runtime
            and getattr(runtime, "journal", None) is not None
            and getattr(runtime, "journal", None) is getattr(active, "journal", None)):
        return active
    return runtime


def _store_result(runtime: object, key: str, result: VisibleRefreshResult) -> None:
    if result.status == "PASS":
        live_runtime = _live_runtime(runtime)
        targets = (runtime,) if live_runtime is runtime else (runtime, live_runtime)
        for target in targets:
            try:
                setattr(target, "_visible_refresh_pending_cues", [])
                setattr(target, "_visible_refresh_request_cues", None)
            except (AttributeError, TypeError):
                pass
    cache = getattr(runtime, "_visible_refresh_results", None)
    if result.status == "UNAVAILABLE":
        if isinstance(cache, dict):
            cache.pop(key, None)
        return
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(runtime, "_visible_refresh_results", cache)
        except (AttributeError, TypeError):
            return
    cache[key] = result
    if len(cache) > 32:
        oldest = next(iter(cache))
        if oldest != key:
            cache.pop(oldest, None)


def _queue_failure(
        runtime: object, failure: VisibleFailure, candidate_revision: str,
        assertion: str | None,
) -> None:
    runtime = _live_runtime(runtime)
    pending = getattr(runtime, "_visible_refresh_pending_cues", None)
    seen = getattr(runtime, "_visible_refresh_cued_failures", set())
    identity = failure.identity
    pending = [
        row for row in pending if isinstance(row, Mapping)
        and row.get("failure_identity") != identity
        and row.get("failure_identity") not in seen
        and row.get("test_id") == failure.test_id
        # With an identified assertion, its latest output supersedes earlier
        # values and any previously failing assertion in the same test.
        and assertion is None and row.get("assertion") is None
    ] if isinstance(pending, list) else []
    pending.append({
        "candidate_revision": candidate_revision,
        "failure_identity": identity,
        "test_id": failure.test_id,
        "assertion": assertion,
        "cue": failure.cue,
    })
    setattr(runtime, "_visible_refresh_pending_cues", pending)


def _pending_cues(runtime: object, current_revision: str) -> dict[str, str]:
    pending = getattr(runtime, "_visible_refresh_pending_cues", ())
    current_tests = {
        row.get("test_id") for row in pending
        if isinstance(row, Mapping)
        and row.get("candidate_revision") == current_revision
    }
    seen = getattr(runtime, "_visible_refresh_cued_failures", set())
    cues: dict[str, str] = {}
    for row in pending:
        if isinstance(row, Mapping):
            if (row.get("candidate_revision") != current_revision
                    and row.get("test_id") not in current_tests):
                continue
            cue = row.get("cue")
            identity = row.get("failure_identity")
        elif isinstance(row, str):
            cue = identity = row
        else:
            continue
        if isinstance(cue, str) and cue and isinstance(identity, str) and identity not in seen:
            cues[identity] = cue
    return cues


_CUE_MESSAGE = re.compile(
    r"Visible test \S+ failed\. Observed .*; expected .*\. Product owner: .*\. "
    r"Repair this product behavior, then rerun the visible checks\.", re.DOTALL)


def is_cue_message(message: object) -> bool:
    """True for a rendered cue row exactly as append_pending_cues writes it."""
    return (isinstance(message, Mapping) and set(message) == {"role", "content"}
            and message.get("role") == "user" and isinstance(message.get("content"), str)
            and _CUE_MESSAGE.fullmatch(message["content"]) is not None)


def _cue_insertion_index(
        messages: Sequence[Mapping[str, object]], capture: object,
) -> int | None:
    from kernel_stateframe_framefit5 import (
        FrameFit5Error, _validated_exchange_and_volatile_tail, has_framefit5_state,
    )

    if (not all(isinstance(row, Mapping) for row in messages)
            or not has_framefit5_state(messages)):
        return len(messages)

    from kernel_cache_layout_view import is_cache_layout

    # The producer runs on the canonical draft. A projected body owns its
    # row positions through its overlay and cannot accept a late insertion.
    if is_cache_layout(messages):
        return None
    try:
        _, exchange_start, _ = _validated_exchange_and_volatile_tail(messages)
    except FrameFit5Error:
        return None
    suffix = list(getattr(capture, "_framefit5_newest_user_suffix", ()))
    start = exchange_start - len(suffix)
    # A cue is a host fact. Inserting into a stale boundary could make the
    # cue stand in for missing user input. Leave that draft for validation.
    if start < 0 or messages[start:exchange_start] != suffix:
        return None
    return start


def append_pending_cues(
        messages: object, runtime: object, *, request_id: str | None = None,
) -> bool:
    """Render current cues, leaving captured requests pending until delivery."""
    if not isinstance(messages, list):
        return False
    # Use the candidate's capture for placement and the live runtime for the
    # queue. During replacement their request IDs can differ.
    capture = getattr(runtime, "_active_capture", None)
    captured_request = (
        request_id is not None and getattr(capture, "request_id", None) == request_id)
    runtime = _live_runtime(runtime)
    current_revision = _candidate_revision(runtime)
    if current_revision is None:
        return False

    pending = _pending_cues(runtime, current_revision)
    cues = list(pending.values())
    key = (request_id, current_revision)
    if not captured_request:
        # Direct callers deliver the message list immediately. Keep same-ID
        # refits idempotent for callers outside the request transport lifecycle.
        previous = getattr(runtime, "_visible_refresh_request_cues", None)
        if request_id and previous and previous[0] == key:
            cues = [*previous[1], *cues]
    new_messages = [{"role": "user", "content": cue} for cue in dict.fromkeys(cues)]
    additions = [message for message in new_messages if message not in messages]
    if additions:
        insertion = _cue_insertion_index(messages, capture)
        if insertion is None:
            return False
        messages[insertion:insertion] = additions
    if not captured_request:
        if pending:
            runtime._visible_refresh_cued_failures = (
                getattr(runtime, "_visible_refresh_cued_failures", set()) | pending.keys())
        if request_id and cues:
            runtime._visible_refresh_request_cues = (key, tuple(cues))
        elif not request_id and getattr(runtime, "_visible_refresh_pending_cues", ()):
            runtime._visible_refresh_pending_cues = []
    return bool(additions)


def note_cue_delivery(runtime: object, messages: Sequence[object]) -> None:
    """Record cues that appeared in a request answered by the provider."""
    runtime = _live_runtime(runtime)
    if not getattr(runtime, "_visible_refresh_pending_cues", ()) or not enabled():
        return
    current_revision = _candidate_revision(runtime)
    if current_revision is None:
        return
    delivered = {
        row["content"] for row in messages
        if isinstance(row, Mapping) and row.get("role") == "user"
        and isinstance(row.get("content"), str)
    }
    identities = {identity for identity, cue in _pending_cues(runtime, current_revision).items()
                  if cue in delivered}
    if identities:
        runtime._visible_refresh_cued_failures = (
            getattr(runtime, "_visible_refresh_cued_failures", set()) | identities)


def refresh(
        runtime: object, *, edit_receipt: Mapping[str, object] | None = None,
        force: bool = False,
) -> VisibleRefreshResult:
    """Run the complete visible selector set once for each exact candidate revision."""
    if not enabled():
        return VisibleRefreshResult("OFF", None)
    selectors = _selectors(runtime)
    from kernel_original_tests import runtime_original_test_refusal
    if refusal := runtime_original_test_refusal(runtime):
        return VisibleRefreshResult("UNAVAILABLE", None, selectors, reason=refusal)
    if not selectors:
        return VisibleRefreshResult("NO_CHECKS", None)
    revision = _candidate_revision(runtime)
    if revision is None:
        return VisibleRefreshResult("UNAVAILABLE", None, selectors,
                                    reason="current product revision is unavailable")
    if not force and _last_check_changed_candidate(runtime, revision, selectors):
        return VisibleRefreshResult("UNAVAILABLE", revision, selectors,
                                    reason="candidate changed while visible checks were running")
    key = _cache_key(revision, selectors, _test_harness_revision(runtime))
    cache = getattr(runtime, "_visible_refresh_results", None)
    if not force and isinstance(cache, Mapping):
        saved = cache.get(key)
        if isinstance(saved, VisibleRefreshResult) and saved.status != "UNAVAILABLE":
            return saved

    before_revision = revision
    for attempt in range(2):
        try:
            exit_code, output, complete_scope = _run_check(
                runtime, selectors, before_revision, edit_receipt)
        except Exception as error:  # noqa: BLE001 - inability to refresh must fail closed
            result = VisibleRefreshResult(
                "UNAVAILABLE", before_revision, selectors,
                reason=f"visible check runner failed ({type(error).__name__})")
            _store_result(runtime, key, result)
            return result
        if refusal := runtime_original_test_refusal(runtime):
            return VisibleRefreshResult("UNAVAILABLE", before_revision, selectors, reason=refusal)
        after_revision = _candidate_revision(runtime)
        if after_revision is None or after_revision != before_revision:
            if (attempt == 0 and after_revision is not None
                    and not _last_check_changed_candidate(runtime, after_revision, selectors)):
                before_revision = after_revision
                key = _cache_key(
                    before_revision, selectors, _test_harness_revision(runtime))
                continue
            result = VisibleRefreshResult(
                "UNAVAILABLE", after_revision, selectors, output,
                reason="candidate changed while visible checks were running")
            _store_result(runtime, key, result)
            return result
        if not complete_scope or exit_code is None:
            result = VisibleRefreshResult(
                "UNAVAILABLE", before_revision, selectors, output,
                reason="visible check did not cover every task selector")
        else:
            result = _completed_check(runtime, before_revision, selectors, exit_code, output)
        _store_result(runtime, key, result)
        return result
    return VisibleRefreshResult("UNAVAILABLE", before_revision, selectors,
                                reason="candidate kept changing during visible checks")


def before_done(runtime: object) -> VisibleRefreshResult:
    """Require a current result before the completion reducer can accept done."""
    return refresh(runtime)


def after_product_edit(
        runtime: object, receipt: Mapping[str, object],
) -> VisibleRefreshResult:
    """Refresh after the runtime has applied a product edit and scheduled prior checks."""
    if receipt.get("result_class") != "APPLIED":
        return VisibleRefreshResult("OFF", None)
    if not enabled():
        return VisibleRefreshResult("OFF", None)
    is_product_edit = getattr(runtime, "_is_product_edit", None)
    if callable(is_product_edit) and not is_product_edit(receipt):
        return VisibleRefreshResult("OFF", _candidate_revision(runtime))
    selectors = _selectors(runtime)
    revision = _candidate_revision(runtime)
    if not selectors:
        return VisibleRefreshResult("NO_CHECKS", revision)
    if revision is not None:
        reused = _reuse_edit_check(runtime, receipt, revision, selectors)
        if reused is not None:
            _store_result(
                runtime,
                _cache_key(revision, selectors, _test_harness_revision(runtime)),
                reused,
            )
            return reused
    return refresh(runtime, edit_receipt=receipt, force=True)


__all__ = [
    "MODE_ENV", "ProductFrame", "VisibleFailure", "VisibleRefreshResult",
    "enabled", "cached_result", "deepest_product_frame", "failure_from_output",
    "append_pending_cues", "is_cue_message", "refresh", "before_done", "after_product_edit",
]
