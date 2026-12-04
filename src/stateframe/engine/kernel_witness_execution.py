"""Host receipts for the blind spec-witness rail.

The state argument is the rail's mutable `runtime._blind_witness_state` mapping.
The host refreshes it against the current workspace before each spec reconciliation.
It holds the latest tree's receipts and delivery IDs as checkpointable data.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

_LOGGER = logging.getLogger(__name__)
_STATE_KEY = "witness_execution"
_OBSERVATION_LIMIT = 600
_OUTCOMES = {"pass", "product_red", "setup_error"}
_RESULT_PREFIX = "STATEFRAME_WITNESS_RESULT "


@dataclass(frozen=True)
class WitnessVerdict:
    obligation_id: str
    node_id: str
    revision: str
    outcome: str
    observation: str
    receipt_id: str


def _switch(name: str, *, default: str) -> str:
    value = os.environ.get(name, default)
    return "off" if value.strip().lower() == "off" else "on"


def mode() -> str:
    return _switch("STATEFRAME_WITNESS_EXECUTION", default="on")


RED_LABEL = "generated check, failing"
REGRESSED_LABEL = "generated check, failing, previously passing"


def _rail_state(state: object) -> Mapping | None:
    """Accept the rail mapping itself or the runtime that owns it."""
    if not isinstance(state, Mapping):
        state = getattr(state, "_blind_witness_state", None)
    return state if isinstance(state, Mapping) else None


def current_verdicts(state: object) -> tuple[WitnessVerdict, ...]:
    state = _rail_state(state)
    if mode() == "off" or state is None:
        return ()
    execution = state.get(_STATE_KEY)
    if not isinstance(execution, Mapping) or not execution.get("revision"):
        return ()
    return tuple(WitnessVerdict(**row) for row in execution["receipts"]
                 if row["revision"] == execution["revision"])


def pending_product_reds(state: object) -> tuple[WitnessVerdict, ...]:
    verdicts = current_verdicts(state)
    if not verdicts:
        return ()
    execution = _rail_state(state)[_STATE_KEY]
    delivered = execution["delivered"]
    advisory = execution.get("advisory", {})
    return tuple(verdict for verdict in verdicts
                 if verdict.outcome == "product_red" and verdict.receipt_id not in delivered
                 and verdict.receipt_id not in advisory)


def red_label(state: object, verdict: WitnessVerdict) -> str:
    """Wire label for a deliverable red; a spec verdict is never claimed."""
    rail = _rail_state(state)
    execution = rail.get(_STATE_KEY) if rail is not None else None
    if isinstance(execution, Mapping) and verdict.receipt_id in execution.get("regressed", {}):
        return REGRESSED_LABEL
    return RED_LABEL


def mark_delivered(state, verdicts, wire_request_id: str) -> None:
    if not wire_request_id:
        return
    pending = set(pending_product_reds(state))
    for verdict in verdicts:
        if verdict in pending:
            _rail_state(state)[_STATE_KEY]["delivered"][verdict.receipt_id] = wire_request_id


_BACKTICKED = re.compile(r"`([^`\n]+)`")
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_CODE_LIKE = re.compile(
    r"\b(?:[A-Za-z]+_[A-Za-z0-9_]+|_[A-Za-z0-9_]+|[a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*"
    r"|[A-Za-z_]\w*(?=\())"
)


def _clause_symbols(state: object, ident: str) -> tuple[str, ...]:
    """Code names the clause itself spells out (backticked, snake_case, camelCase, calls)."""
    mapped = _rail_state(state)
    spec = mapped.get("spec_obligations") if mapped is not None else None
    rows = spec.get("obligations") if isinstance(spec, Mapping) else None
    row = next((item for item in rows or () if isinstance(item, Mapping) and item.get("id") == ident), None)
    if row is None:
        return ()
    source = row.get("source")
    texts = [str(row.get("obligation") or ""), str(row.get("check") or ""),
             str(source.get("quote") or "") if isinstance(source, Mapping) else ""]
    names: dict[str, None] = {}
    for text in texts:
        for quoted in _BACKTICKED.findall(text):
            for dotted in _DOTTED.findall(quoted):
                names[dotted.rpartition(".")[2]] = None
        for token in _CODE_LIKE.findall(_BACKTICKED.sub(" ", text)):
            names[token] = None
    return tuple(names)


def _references_symbol(source: bytes, symbols: Sequence[str]) -> bool:
    """A clause that names no symbol cannot fail this calibration."""
    if not symbols:
        return True
    text = source.decode("utf-8", errors="replace")
    return any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) for name in symbols)


def group_by_obligation(
    verdicts: Sequence[WitnessVerdict],
) -> dict[str, list[WitnessVerdict]]:
    groups: dict[str, list[WitnessVerdict]] = {}
    for verdict in verdicts:
        groups.setdefault(verdict.obligation_id, []).append(verdict)
    return groups


def workspace_unavailable(verdict: WitnessVerdict) -> bool:
    return verdict.outcome == "setup_error" and verdict.observation.startswith("WorkspaceError:")


def obligation_outcome(verdicts: Sequence[WitnessVerdict]) -> str:
    """A witness with several nodes passes only when each of them passed."""
    outcomes = {verdict.outcome for verdict in verdicts}
    if "product_red" in outcomes:
        return "product_red"
    return "pass" if outcomes == {"pass"} else "setup_error"


def _pytest_child(selector, root, result_prefix):
    """Run inside the check sandbox with only pytest and the project's imports."""
    import json
    import traceback
    from pathlib import Path

    import pytest

    root = Path(root)
    selected = []
    phases = {}
    failures = {}

    class Observation:
        @pytest.hookimpl(trylast=True)
        def pytest_collection_finish(self, session):
            selected.extend(item.nodeid for item in session.items)
            if selected != [selector]:
                # Discover parametrized node IDs without running a group.
                session.items.clear()

        def pytest_runtest_logreport(self, report):
            phases[report.when] = report.outcome
            if hasattr(report, "wasxfail"):
                phases[report.when] = "xfail"

        def pytest_exception_interact(self, node, call, report):
            phase = getattr(report, "when", "collect")
            error = call.excinfo.value
            if phase == "collect" and error.__cause__ is not None:
                error = error.__cause__
            product_frame = ""
            for frame, line in traceback.walk_tb(error.__traceback__):
                if (phase == "call" and frame.f_globals.get("__name__") in {"unittest.case", "unittest.async_case"}
                        and frame.f_code.co_name in {"_callSetUp", "_callTearDown", "_callCleanup"}):
                    phase = "setup" if frame.f_code.co_name == "_callSetUp" else "teardown"
                path = Path(frame.f_code.co_filename)
                path = (root / path).resolve()
                if not path.is_relative_to(root):
                    continue
                relative = path.relative_to(root)
                harness = (
                    relative.as_posix() == selector.partition("::")[0]
                    or any(part in {"test", "tests"} for part in relative.parts[:-1])
                    or relative.name == "conftest.py" or relative.name.startswith("test_")
                    or relative.name.endswith("_test.py")
                )
                product_frame = "" if harness else f"{relative}:{line} in {frame.f_code.co_name}"

            outcome = "setup_error"
            if phase == "call" and (product_frame or isinstance(error, AssertionError)):
                outcome = "product_red"
            failure = " ".join(f"{type(error).__name__}: {error}".split())
            frame_suffix = f" [{product_frame}]"[:300] if product_frame else ""
            failures[phase] = [outcome, failure[:600 - len(frame_suffix)] + frame_suffix]

    status = pytest.main(
        ["-q", "--tb=no", "-p", "no:cacheprovider", "--rootdir", str(root), "--", selector],
        plugins=[Observation()],
    )
    outcome, observation = "setup_error", f"LookupError: pytest node not found ({selector})"
    call_failure = failures.get("call")
    if call_failure is not None and call_failure[0] == "product_red":
        outcome, observation = call_failure
    elif failures:
        for phase in ("collect", "setup", "teardown", "call"):
            if phase in failures:
                outcome, observation = failures[phase]
                break
    elif selected == [selector]:
        if status == 0 and phases == {"setup": "passed", "call": "passed", "teardown": "passed"}:
            outcome, observation = "pass", "passed"
        else:
            observation = "PytestError: selected node did not complete with an ordinary pass or failure"
    print(result_prefix + json.dumps([selected, outcome, observation[:600]], ensure_ascii=True))
    return int(status)


def _tree_revision(root: Path) -> str:
    from kernel_blind_witness import _WITNESS_COPY_IGNORED
    from kernel_effects import EffectError, manifest_digest, scan

    try:
        manifest = scan(root, exclude=lambda path: path.rpartition("/")[2] in _WITNESS_COPY_IGNORED)
    except (OSError, EffectError, ValueError) as error:
        _LOGGER.warning("Witness tree revision unavailable (%s)", type(error).__name__)
        return ""
    return "sha256:" + manifest_digest(manifest)


def _selectors(source: bytes, path: str, ident: str) -> tuple[str, ...]:
    from kernel_blind_witness import _python_test_candidates

    try:
        tests = _python_test_candidates(ast.parse(source, filename=path))
    except (SyntaxError, ValueError, RecursionError):
        tests = None
    if not tests:
        return (f"{path}::test_{ident}_behavior",)
    return tuple(dict.fromkeys(
        f"{path}::{test_class.name}::{test.name}" if test_class else f"{path}::{test.name}"
        for test, test_class in tests
    ))


def _execute_selector(root: Path, selector: str, ident: str, revision: str,
                      journal: object, timeout: float) -> tuple[tuple[str, ...], str, str]:
    from kernel_blind_witness import (
        _copy_witness_workspace,
        _run_witness_sandboxed,
        _witness_test_environment,
        _witness_test_python,
    )

    path = selector.partition("::")[0]
    try:
        with tempfile.TemporaryDirectory(prefix="stateframe-witness-node-") as temporary:
            workspace = Path(temporary) / "workspace"
            copy_error = _copy_witness_workspace(
                root, workspace, journal=journal, obligation_id=ident, relative=path,
            )
            if copy_error:
                return (), "setup_error", f"WorkspaceError: {copy_error}"
            if _tree_revision(workspace) != revision:
                return (), "setup_error", "WorkspaceError: witness snapshot revision changed"
            environment = _witness_test_environment(workspace)
            script = (
                "import sys, pytest\nsys.path[:0] = " + repr(environment["PYTHONPATH"].split(os.pathsep))
                + "\n" + inspect.getsource(_pytest_child)
                + "\nraise SystemExit(_pytest_child(*sys.argv[1:]))"
            )
            execution = _run_witness_sandboxed(
                [_witness_test_python(), "-I", "-B", "-c", script, selector, str(workspace), _RESULT_PREFIX],
                workspace, environment=environment, timeout=timeout,
            )
    except (OSError, RuntimeError, ValueError) as error:
        return (), "setup_error", f"WorkspaceError: node sandbox could not run ({type(error).__name__})"
    if getattr(execution, "timed_out", False):
        return (), "setup_error", "TimeoutError: pytest node exceeded its time limit"
    completed = getattr(execution, "completed", None)
    stdout = getattr(completed, "stdout", "")
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    line = stdout.rstrip().rpartition("\n")[2] if isinstance(stdout, str) else ""
    if line.startswith(_RESULT_PREFIX):
        try:
            selected, outcome, observation = json.loads(line[len(_RESULT_PREFIX):])
        except (ValueError, TypeError):
            pass
        else:
            if (isinstance(selected, list) and all(isinstance(node, str) for node in selected)
                    and isinstance(outcome, str) and outcome in _OUTCOMES
                    and isinstance(observation, str) and (
                        outcome == "setup_error" or
                        (selected == [selector] and completed.returncode == (0 if outcome == "pass" else 1))
                    )):
                return tuple(selected), outcome, observation[:_OBSERVATION_LIMIT]
    return (), "setup_error", "WorkspaceError: no valid host observation for selected node"


def _verdict(ident: str, node: str, revision: str, outcome: str, observation: str) -> WitnessVerdict:
    identity = json.dumps((ident, node, revision, outcome, observation), ensure_ascii=True)
    receipt_id = "witness-receipt:" + hashlib.sha256(identity.encode()).hexdigest()
    return WitnessVerdict(ident, node, revision, outcome, observation, receipt_id)


def _execute_file(root: Path, ident: str, path: str, digest: str, revision: str,
                  journal: object, timeout: float) -> list[WitnessVerdict]:
    from kernel_blind_witness import _safe_witness_file

    safe_file = _safe_witness_file(root, path)
    try:
        source = safe_file[0].read_bytes() if safe_file is not None and safe_file[1] == path else None
    except OSError:
        source = None
    if source is None or hashlib.sha256(source).hexdigest() != digest:
        return [_verdict(ident, f"{path}::test_{ident}_behavior", revision, "setup_error",
                         "WorkspaceError: witness is unavailable or its authored digest changed")]
    deadline = time.monotonic() + timeout

    def run(selector: str) -> tuple[tuple[str, ...], str, str]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return (), "setup_error", "TimeoutError: witness exhausted its time limit"
        return _execute_selector(root, selector, ident, revision, journal, remaining)

    verdicts = []
    for selector in _selectors(source, path, ident):
        selected, outcome, observation = run(selector)
        if selected and all(node.startswith(selector + "[") and node.endswith("]") for node in selected):
            for node in dict.fromkeys(selected):
                _, outcome, observation = run(node)
                verdicts.append(_verdict(ident, node, revision, outcome, observation))
        else:
            verdicts.append(_verdict(ident, selector, revision, outcome, observation))
    return verdicts


def execute_current(root: Path, state: dict, journal: object,
                    *, timeout: float | None = None) -> tuple[WitnessVerdict, ...]:
    """Execute active witnesses once against the current revision and publish host receipts."""
    from kernel_blind_witness import (
        WITNESS_PROCESS_TIMEOUT_SECONDS,
        _witness_records,
        witness_paths,
    )

    if mode() == "off":
        return ()
    paths = witness_paths(state)
    if not paths:
        state.pop(_STATE_KEY, None)
        return ()
    root = root.resolve()
    revision = _tree_revision(root)
    if not revision:
        state.pop(_STATE_KEY, None)
        return ()
    records = _witness_records(state)
    sources = {
        ident: {"path": path, "sha256": records[ident]["sha256"]}
        for ident, path in paths.items() if isinstance(records[ident], Mapping)
    }
    previous = state.get(_STATE_KEY, {})
    if previous.get("revision") == revision and previous.get("sources") == sources:
        cached = current_verdicts(state)
        if not any(workspace_unavailable(verdict) for verdict in cached):
            return cached
    rows = []
    for ident, source in sources.items():
        rows.extend(_execute_file(
            root, ident, source["path"], source["sha256"], revision, journal,
            timeout if timeout is not None else WITNESS_PROCESS_TIMEOUT_SECONDS,
        ))
    if _tree_revision(root) != revision:
        state.pop(_STATE_KEY, None)
        return ()
    receipts = [asdict(verdict) for verdict in rows]
    emitter = getattr(journal, "emit", None)
    advisory = dict(previous.get("advisory", {}))
    passed = dict(previous.get("passed", {}))
    regressed = dict(previous.get("regressed", {}))
    uncalibrated = _uncalibrated_witnesses(root, state, sources)
    for verdict in rows:
        reason = uncalibrated.get(verdict.obligation_id)
        if verdict.outcome == "pass" and reason is None:
            passed[verdict.node_id] = verdict.receipt_id
        elif verdict.outcome == "product_red" and verdict.receipt_id not in advisory:
            if reason is not None:
                advisory[verdict.receipt_id] = reason
                _emit(emitter, "witness_red_advisory", obligation_id=verdict.obligation_id,
                      node_id=verdict.node_id, receipt_id=verdict.receipt_id, reason=reason)
            elif verdict.node_id in passed and verdict.receipt_id not in regressed:
                regressed[verdict.receipt_id] = passed[verdict.node_id]
                _emit(emitter, "witness_regressed", obligation_id=verdict.obligation_id,
                      node_id=verdict.node_id, prev_receipt=passed[verdict.node_id],
                      new_receipt=verdict.receipt_id)
    for fields in receipts:
        _emit(emitter, "witness_executed", **fields)
    state[_STATE_KEY] = {
        "revision": revision, "sources": sources,
        "delivered": previous.get("delivered", {}), "receipts": receipts,
        "advisory": advisory, "passed": passed, "regressed": regressed,
    }
    return tuple(rows)


def _emit(emitter: object, kind: str, **fields: object) -> None:
    if callable(emitter):
        emitter(kind, producer="kernel_witness_execution", dispatch=False, **fields)


def _uncalibrated_witnesses(root: Path, state: Mapping, sources: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    """Obligation id -> reason, for witnesses that never name the clause's symbol."""
    result: dict[str, str] = {}
    for ident, source in sources.items():
        symbols = _clause_symbols(state, ident)
        try:
            text = (root / source["path"]).read_bytes()
        except OSError:
            continue
        if not _references_symbol(text, symbols):
            result[ident] = "witness does not reference the clause's named symbol"
    return result
