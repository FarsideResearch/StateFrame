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
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Literal, TypedDict

if __package__:
    from .kernel_coroutine_checks import COROUTINE_NOTE, coroutine_checks, plugin_source
else:
    from kernel_coroutine_checks import COROUTINE_NOTE, coroutine_checks, plugin_source

_LOGGER = logging.getLogger(__name__)
_STATE_KEY = "witness_execution"
_RESHOW_KEY = "witness_red_reshow"
NOT_RAISED_NOTE = ("The check expected an exception here and none was raised. "
                   "The check itself may be wrong, so this failure does not hold up done.")
_FROZEN_KEY = "witness_frozen"
_ATOM_CHECKS = "decomp_atom_checks"
_OBSERVATION_LIMIT = 600
_OUTCOMES = {"pass", "product_red", "setup_error"}
_RESULT_PREFIX = "STATEFRAME_WITNESS_RESULT "
CONSTRUCTION_PREFIX = "construction: "
_VISIBLE_SOURCE = "visible_regression"
_VISIBLE_PASS = "Previously failing public pytest node passed"
_VISIBLE_RED = "Previously passing public pytest node failed"


@dataclass(frozen=True)
class WitnessVerdict:
    obligation_id: str
    node_id: str
    revision: str
    outcome: str
    observation: str
    receipt_id: str
    source: str | None = None
    failure_location: str = ""
    # The check expected an exception from the product and none was raised.
    not_raised: bool = False
    # StateFrame ran this coroutine check itself, because no pytest plugin of the project did.
    coroutine: bool = False


class FrozenAtomPass(TypedDict):
    node_id: str
    source_digest: str
    revision: str


@dataclass(frozen=True)
class VisibleCheckResult:
    """Public check verdict and exact pytest outcomes from that same execution."""

    passed: bool
    outcomes: Mapping[str, str]
    failures: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    carried_failures: frozenset[str] = frozenset()


def _switch(name: str, *, default: str) -> str:
    value = os.environ.get(name, default)
    return "off" if value.strip().lower() == "off" else "on"


def mode() -> str:
    if decomp_atoms_enabled() or _decoupled_active():
        return "on"
    return _switch("STATEFRAME_WITNESS_EXECUTION", default="on")


def visible_no_break_enabled() -> bool:
    return _switch("STATEFRAME_VISIBLE_NO_BREAK", default="on") == "on"


def decomp_atoms_enabled() -> bool:
    return os.environ.get("STATEFRAME_DECOMP_ATOMS", "off").strip().lower() == "on"


def register_atom_check(state: dict, *, atom: str, node: str, source_digest: str,
                        public_basis: str = "", assertion_line: int = 0,
                        witness_id: str | None = None, validity: Mapping | None = None) -> None:
    """Bind TESTMAKER's exact node and optional host attestation to an authored digest.

    After a construction repair, register the new digest and supply fresh public
    evidence if the repaired check has been validated. The attestation applies
    to the node as a whole because the executor classifies node outcomes.
    Admitted sources reference their authored witness record by witness ID.
    """
    if __package__:
        from .kernel_blind_witness import is_witness_path
    else:
        from kernel_blind_witness import is_witness_path

    path, separator, name = node.partition("::")
    if (not re.fullmatch(r"[A-Za-z0-9_.:-]+", atom)
            or not separator or not name or not is_witness_path(path)
            or PurePosixPath(path).is_absolute() or PurePosixPath(path).as_posix() != path
            or "\\" in path or any(ord(char) < 32 or ord(char) == 127 for char in node)
            or not re.fullmatch(r"[0-9a-f]{64}", source_digest)
            or (witness_id is not None and not re.fullmatch(r"O[1-9][0-9]*", witness_id))
            or type(assertion_line) is not int or assertion_line < 0
            or bool(public_basis.strip()) != bool(assertion_line)):
        raise ValueError("invalid generated check binding")
    binding = {
        "path": path, "sha256": source_digest, "node": node,
        "public_basis": public_basis.strip(), "assertion_line": assertion_line,
    }
    if witness_id is not None:
        binding.update(witness_id=witness_id, validity=validity)
    state.setdefault(_ATOM_CHECKS, {})[atom] = binding


def decoupled() -> bool:
    """Read the opt-in switch independently of feature applicability."""
    return os.environ.get("STATEFRAME_WITNESS_DECOUPLED", "off").strip().lower() == "on"


def _decoupled_active() -> bool:
    if not decoupled():
        return False
    if __package__:
        from .kernel_blind_witness import enabled
    else:
        from kernel_blind_witness import enabled

    return enabled()


RED_LABEL = "generated check, failing"
REGRESSED_LABEL = "generated check, failing, previously passing"


def _rail_state(state: object) -> Mapping | None:
    """Accept the rail mapping itself or the runtime that owns it."""
    if not isinstance(state, Mapping):
        state = getattr(state, "_blind_witness_state", None)
    return state if isinstance(state, Mapping) else None


def atom_checks(state: object) -> Mapping:
    """Return registered exact-node bindings from the active witness rail."""
    rail = _rail_state(state)
    return rail.get(_ATOM_CHECKS, {}) if decomp_atoms_enabled() and rail is not None else {}


def list_construction_defects(state: object) -> tuple[dict[str, str], ...]:
    """Expose the current prefixed verdicts to TESTMAKER as a repair queue."""
    if not decomp_atoms_enabled():
        return ()
    rail = _rail_state(state)
    if rail is None:
        return ()
    sources = rail.get(_STATE_KEY, {}).get("sources", {})
    return tuple({
        "atom": row.obligation_id, "node": row.node_id, "revision": row.revision,
        "source_digest": sources[row.obligation_id]["sha256"],
        "observation": row.observation, "receipt": row.receipt_id,
    } for row in current_verdicts(rail) if is_construction_defect(row))


def is_construction_defect(verdict: WitnessVerdict) -> bool:
    return verdict.outcome == "setup_error" and verdict.observation.startswith(CONSTRUCTION_PREFIX)


def current_verdicts(state: object) -> tuple[WitnessVerdict, ...]:
    state = _rail_state(state)
    if state is None:
        return ()
    execution = state.get(_STATE_KEY)
    if (not isinstance(execution, Mapping) or not execution.get("revision")
            or bool(execution.get("decomp_atoms")) != decomp_atoms_enabled()):
        return ()
    bindings = atom_checks(state)
    sources = execution["sources"] if execution.get("decomp_atoms") else {}
    witnesses_on = mode() == "on"
    visible_on = visible_no_break_enabled()
    return tuple(WitnessVerdict(**row) for row in execution["receipts"]
                 if row["revision"] == execution["revision"]
                 and (visible_on if row.get("source") == _VISIBLE_SOURCE else witnesses_on)
                 and (row["obligation_id"] not in bindings
                      or sources.get(row["obligation_id"]) == bindings[row["obligation_id"]]))


def _testmaker_admission(rail: Mapping | None) -> Mapping | None:
    if rail is not None and os.environ.get("STATEFRAME_TESTMAKER", "off").strip().lower() == "on":
        return rail.get("testmaker_admission")
    return None


def frozen_atom_digest(state: object, verdict: WitnessVerdict) -> str | None:
    """Identify an exact, calibrated node result from the current frozen execution."""
    rail = _rail_state(state)
    atom = verdict.obligation_id
    binding = atom_checks(rail).get(atom)
    if binding is None or verdict.source == _VISIBLE_SOURCE or not binding.get("public_basis"):
        return None
    execution = rail.get(_STATE_KEY, {})
    if (verdict.revision != execution.get("revision")
            or verdict.receipt_id in execution.get("advisory", {})
            or execution.get("sources", {}).get(atom) != binding
            or execution.get("frozen_available", {}).get(atom) is not True):
        return None
    node = binding["node"]
    if (verdict.node_id == node or ("witness_id" in binding
            and verdict.node_id.startswith(node + "[") and verdict.node_id.endswith("]"))):
        return binding["sha256"]
    return None


def released_product_reds(state: object, verdicts: Sequence[WitnessVerdict]
                          ) -> dict[str, WitnessVerdict]:
    """Match current-tree verdicts to the frozen passes recorded at a green release."""
    rail = _rail_state(state)
    admission = _testmaker_admission(rail)
    if not admission or not (released := admission.get("released")):
        return {}
    result = {}
    for verdict in verdicts:
        if verdict.outcome != "product_red":
            continue
        atom = verdict.obligation_id
        clause = admission["atom_clauses"].get(atom)
        if clause in admission["retired"]:
            continue
        proof = released.get(clause, {}).get("passes", {}).get(atom)
        if (proof and verdict.node_id == proof["node_id"] and verdict.revision != proof["revision"]
                and frozen_atom_digest(state, verdict) == proof["source_digest"]):
            result[atom] = verdict
    return result if not result or reds_are_current(state, require_root=True) else {}


def _product_reds(state: object, scope: Literal["open", "scheduled", "status"]) -> tuple[WitnessVerdict, ...]:
    verdicts = current_verdicts(state)
    if not verdicts:
        return ()
    rail = _rail_state(state)
    advisory = rail[_STATE_KEY].get("advisory", {})
    reds = tuple(verdict for verdict in verdicts
                 if verdict.outcome == "product_red" and verdict.receipt_id not in advisory
                 and (scope != "open" or may_refuse_done(verdict)))
    admission = _testmaker_admission(rail)
    if not admission:
        return reds
    returned = released_product_reds(state, reds)
    owners, live, released = admission["atom_clauses"], admission["live"], admission.get("released", {})
    result = []
    for red in reds:
        clause = owners.get(red.obligation_id)
        if red.source == _VISIBLE_SOURCE or clause is None:
            result.append(red)
        elif clause in released:
            if (scope == "open" or clause in live) and returned.get(red.obligation_id) == red:
                result.append(red)
        elif scope == "status" or clause in live:
            result.append(red)
    return tuple(result)


def may_refuse_done(verdict: WitnessVerdict) -> bool:
    """Some failures are reported and never hold up done."""
    return not (verdict.coroutine or verdict.not_raised)


def only_reported(verdicts: Sequence[WitnessVerdict]) -> bool:
    """True when every failure among the verdicts is one that may not refuse done."""
    return not any(verdict.outcome == "product_red" and may_refuse_done(verdict) for verdict in verdicts)


def waiting_coroutine_checks(state: object) -> frozenset[str]:
    """Obligations whose last results are all from coroutine checks, none of them on the current tree."""
    rail = _rail_state(state)
    execution = rail.get(_STATE_KEY) if rail is not None else None
    if not isinstance(execution, Mapping):
        return frozenset()
    rows = [row for row in execution["receipts"] if row.get("source") != _VISIBLE_SOURCE]
    return frozenset(row["obligation_id"] for row in rows) - frozenset(
        row["obligation_id"] for row in rows
        if not row.get("coroutine") or row["revision"] == execution.get("revision"))


def open_product_reds(state: object) -> tuple[WitnessVerdict, ...]:
    """Return actionable reds, including delivered receipts and returns waiting for a slot."""
    return _product_reds(state, "open")


def scheduled_product_reds(state: object) -> tuple[WitnessVerdict, ...]:
    """Return reds eligible for wire delivery within the active admission groups."""
    return _product_reds(state, "scheduled")


def pending_product_reds(state: object, *, scheduled: bool = False) -> tuple[WitnessVerdict, ...]:
    """Return undelivered reds, optionally limited to those eligible for wire delivery."""
    reds = _product_reds(state, "scheduled" if scheduled else "open")
    if not reds:
        return ()
    delivered = _rail_state(state)[_STATE_KEY]["delivered"]
    return tuple(verdict for verdict in reds if verdict.receipt_id not in delivered)


def proactive_product_reds(state: object) -> tuple[WitnessVerdict, ...]:
    """Hold unsolicited coupled-rail failures until the first public pass."""
    pending = pending_product_reds(state, scheduled=True)
    rail = _rail_state(state)
    if rail is not None and rail.get("hold_proactive_reds"):
        return tuple(red for red in pending if red.source == _VISIBLE_SOURCE)
    return pending


def queue_red_reshow(state: object) -> None:
    rail = _rail_state(state)
    if isinstance(rail, MutableMapping):
        rail[_RESHOW_KEY] = True


def red_reshow_pending(state: object) -> bool:
    rail = _rail_state(state)
    return rail is not None and rail.get(_RESHOW_KEY) is True


def settle_red_reshow(state: object) -> None:
    rail = _rail_state(state)
    if isinstance(rail, MutableMapping):
        rail.pop(_RESHOW_KEY, None)


def red_label(state: object, verdict: WitnessVerdict) -> str:
    """Wire label for a deliverable red; a spec verdict is never claimed."""
    if decomp_atoms_enabled() and verdict.source != _VISIBLE_SOURCE:
        return RED_LABEL
    rail = _rail_state(state)
    execution = rail.get(_STATE_KEY) if rail is not None else None
    if isinstance(execution, Mapping) and verdict.receipt_id in execution.get("regressed", {}):
        return REGRESSED_LABEL
    return RED_LABEL


def red_note(verdict: WitnessVerdict) -> str:
    """What a reader must know about a failing check besides its result."""
    return COROUTINE_NOTE if verdict.coroutine else NOT_RAISED_NOTE if verdict.not_raised else ""


def testmaker_red_was_delivered(state: object, verdict: WitnessVerdict) -> bool:
    if os.environ.get("STATEFRAME_TESTMAKER", "off").strip().lower() != "on":
        return False
    rail = _rail_state(state)
    admission = rail.get("testmaker_admission") if rail is not None else None
    return bool(admission and verdict.obligation_id in admission["atom_clauses"]
                and verdict.receipt_id in rail[_STATE_KEY]["delivered"])


def mark_delivered(state, verdicts, wire_request_id: str) -> None:
    if not wire_request_id:
        return
    pending = set(pending_product_reds(state, scheduled=True))
    rail = _rail_state(state)
    admission = rail.get("testmaker_admission") if rail is not None else None
    for verdict in verdicts:
        if verdict in pending:
            execution = rail[_STATE_KEY]
            receipt = verdict.receipt_id
            execution["delivered"][receipt] = wire_request_id
            pending.remove(verdict)
            if admission and os.environ.get("STATEFRAME_TESTMAKER", "off").strip().lower() == "on":
                from kernel_testmaker import mark_clause_delivered

                mark_clause_delivered(state, admission, verdict.obligation_id)
            if decomp_atoms_enabled() or _decoupled_active():
                execution.setdefault("delivered_at", {})[receipt] = time.time()
                execution.setdefault("pending_repairs", {})[receipt] = {
                    "obligation_id": verdict.obligation_id,
                    "node_id": verdict.node_id,
                    "revision": verdict.revision,
                }
                if decomp_atoms_enabled() and verdict.source != _VISIBLE_SOURCE:
                    execution["pending_repairs"][receipt]["source_digest"] = (
                        execution["sources"][verdict.obligation_id]["sha256"])
                execution.pop("visible_regression", None)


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


def _pytest_child(selector, root, result_prefix, construction_prefix, retain_product_frame="", verbose=""):
    """Run inside the check sandbox with only pytest and the project's imports.

    ``verbose`` (focused failing check) runs pytest with -vv so assertion text is not
    abbreviated, drops the "Full diff" section and reports the failing witness line.
    """
    import _imp
    import json
    import re
    import sys
    import traceback
    from functools import cache
    from importlib.machinery import ModuleSpec
    from pathlib import Path
    from types import CodeType, ModuleType

    import pytest

    root = Path(root)
    witness = (root / selector.partition("::")[0]).resolve()
    selected = []
    phases = {}
    failures = {}
    witness_lines = {}
    not_raised = set()
    get_frozen_object = getattr(_imp, "get_frozen_object", None)

    @cache
    def frozen_code_objects(name):
        if get_frozen_object is None:
            return frozenset()
        try:
            pending = [get_frozen_object(name)]
        except ImportError:
            return frozenset()
        codes = set()
        while pending:
            code = pending.pop()
            codes.add((code.co_filename, code))
            pending.extend(child for child in code.co_consts if type(child) is CodeType)
        return codes

    def interpreter_frame(frame):
        code = frame.f_code
        if not code.co_filename.startswith("<frozen "):
            return False
        spec = frame.f_globals.get("__spec__")
        if type(spec) is not ModuleSpec or spec.origin != "frozen" or type(spec.name) is not str:
            return False
        if spec.name.partition(".")[0] not in sys.stdlib_module_names:
            return False
        module = sys.modules.get(spec.name)
        return (type(module) is ModuleType and module.__dict__ is frame.f_globals
                and (code.co_filename, code) in frozen_code_objects(spec.name))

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
            if (phase == "collect" and isinstance(error, pytest.Collector.CollectError)
                    and error.__cause__ is not None):
                error = error.__cause__
            product_frame = ""
            deepest = ""
            origin = None
            witness_line = 0
            raises_exit = False
            for frame, line in traceback.walk_tb(error.__traceback__):
                if (phase == "call" and frame.f_globals.get("__name__") in {"unittest.case", "unittest.async_case"}
                        and frame.f_code.co_name in {"_callSetUp", "_callTearDown", "_callCleanup"}):
                    phase = "setup" if frame.f_code.co_name == "_callSetUp" else "teardown"
                if (frame.f_code.co_name == "__exit__"
                        and frame.f_globals.get("__name__") in {"_pytest.raises", "_pytest.python_api"}):
                    raises_exit = True
                # The interpreter's virtual filename has no worktree path, nor has our own code.
                if interpreter_frame(frame) or frame.f_globals is coroutine_checks.__globals__:
                    continue
                path = Path(frame.f_code.co_filename)
                path = (root / path).resolve()
                origin = path
                # Preserve red attribution to the innermost workspace frame.
                if not path.is_relative_to(root):
                    continue
                relative = path.relative_to(root)
                if path == witness:
                    witness_line = line
                harness = (
                    path == witness
                    or any(part in {"test", "tests"} for part in relative.parts[:-1])
                    or relative.name == "conftest.py" or relative.name.startswith("test_")
                    or relative.name.endswith("_test.py")
                )
                product_frame = "" if harness else f"{relative}:{line} in {frame.f_code.co_name}"
                if (retain_product_frame and not harness and relative.suffix == ".py"
                        and relative.name != "test.py"
                        and not any(part.startswith(".") for part in relative.parts)):
                    deepest = f"{relative}:{line} in {frame.f_code.co_qualname}"

            outcome = "setup_error"
            if phase == "call" and (product_frame or isinstance(error, AssertionError)):
                outcome = "product_red"
            # pytest.raises found no exception. pytest.fail() in the check raises the same
            # type with any text, so the raising frame decides, not the message.
            missing_raise = (outcome == "setup_error" and phase == "call" and raises_exit and witness_line > 0
                             and isinstance(error, pytest.fail.Exception) and str(error).startswith("DID NOT RAISE"))
            if missing_raise:
                outcome = "product_red"
                not_raised.add(phase)
            construction = outcome == "setup_error" and (phase in {"collect", "setup"} or origin == witness)
            message = str(error)
            if verbose:
                message = re.split(r"\n\s*Full diff:", message, maxsplit=1)[0]
            failure = " ".join(f"{type(error).__name__}: {message}".split())
            if construction:
                failure = construction_prefix + failure
            frame_location = deepest or product_frame
            if missing_raise:
                frame_location = f"{witness.relative_to(root).as_posix()}:{witness_line}"
            frame_suffix = f" [{frame_location}]"[:300] if frame_location and not construction else ""
            failures[phase] = [outcome, failure[:600 - len(frame_suffix)] + frame_suffix]
            witness_lines[phase] = witness_line

    coroutines = coroutine_checks([witness])
    status = pytest.main(
        ["-vv" if verbose else "-q", "--tb=no", "-p", "no:cacheprovider", "--rootdir", str(root), "--", selector],
        plugins=[Observation(), coroutines],
    )
    outcome, observation = "setup_error", f"LookupError: pytest node not found ({selector})"
    reported = None
    call_failure = failures.get("call")
    # A later teardown error must not mask a classified failure in the body.
    if call_failure is not None and (
        call_failure[0] == "product_red" or call_failure[1].startswith(construction_prefix)
    ):
        outcome, observation = call_failure
        reported = "call"
    elif failures:
        for phase in ("collect", "setup", "teardown", "call"):
            if phase in failures:
                outcome, observation = failures[phase]
                reported = phase
                break
    elif selected == [selector]:
        if status == 0 and phases == {"setup": "passed", "call": "passed", "teardown": "passed"}:
            outcome, observation = "pass", "passed"
        else:
            observation = "PytestError: selected node did not complete with an ordinary pass or failure"
    result = [selected, outcome, observation[:600]]
    if verbose:
        result.append(witness_lines.get(reported, 0))
    # One dictionary: the host reads a single trailing entry.
    facts = {name: True for name, on in (("not_raised", reported in not_raised), ("coroutine", coroutines.ran)) if on}
    if facts:
        result.append(facts)
    print(result_prefix + json.dumps(result, ensure_ascii=True))
    return int(status)


def _child_script(python_paths: Sequence[str]) -> str:
    return ("import sys, pytest\nsys.path[:0] = " + repr(list(python_paths))
            + "\n" + plugin_source() + "\n" + inspect.getsource(_pytest_child)
            + "\nraise SystemExit(_pytest_child(*sys.argv[1:]))")


def _tree_revision(root: Path) -> str:
    from kernel_effects import EffectError, manifest_digest, scan_project

    try:
        manifest = scan_project(root)
    except (OSError, EffectError, ValueError) as error:
        _LOGGER.warning("Witness tree revision unavailable (%s)", type(error).__name__)
        return ""
    return "sha256:" + manifest_digest(manifest)


def product_revision(root: Path) -> str:
    """Identify the product files alone, so a receipt can be matched to delivered bytes.

    Generated check files, caches and tool reports are left out: a check rewrites them.
    Empty when the tree cannot be read, which matches nothing.
    """
    from kernel_effects import EffectError, scan_project

    try:
        manifest = scan_project(Path(root).resolve(), exclude=lambda path: path == "tests/_witness")
    except (OSError, EffectError, ValueError) as error:
        _LOGGER.warning("Witness product revision unavailable (%s)", type(error).__name__)
        return ""
    files = sorted((path, entry.kind, entry.digest) for path, entry in manifest.items() if entry.kind != "dir")
    return "sha256:" + hashlib.sha256(json.dumps(files).encode()).hexdigest()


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


def _overlay_frozen(workspace: Path, path: str, source: bytes) -> None:
    target = workspace.resolve() / path
    if target.parent.resolve() != target.parent:
        raise ValueError("witness overlay parent contains a symlink")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Replace the copied directory entry without following a witness-file symlink.
    target.unlink(missing_ok=True)
    with target.open("xb") as output:
        output.write(source)


def _execute_selector(root: Path, selector: str, ident: str, revision: str,
                      journal: object, timeout: float, *, frozen: bytes | None = None,
                      retain_product_frame: bool = False,
                      lines: dict[str, int] | None = None,
                      not_raised: set[str] | None = None,
                      coroutines: set[str] | None = None,
                      ) -> tuple[tuple[str, ...], str, str]:
    """Run one node in the sandbox. ``lines`` (focused failing check) asks for a verbose run
    and receives the failing witness line per selector. ``not_raised`` receives the selector
    when its failure is an expected exception that was not raised, ``coroutines`` when
    StateFrame ran it as a coroutine."""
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
            if frozen is not None:
                _overlay_frozen(workspace, path, frozen)
            environment = _witness_test_environment(workspace)
            script = _child_script(environment["PYTHONPATH"].split(os.pathsep))
            execution = _run_witness_sandboxed(
                [_witness_test_python(), "-I", "-B", "-c", script, selector, str(workspace),
                 _RESULT_PREFIX, CONSTRUCTION_PREFIX,
                 *(["1" if retain_product_frame else "", "1"] if lines is not None
                   else ["1"] if retain_product_frame else [])],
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
            payload = json.loads(line[len(_RESULT_PREFIX):])
            facts = payload.pop() if isinstance(payload, list) and payload and isinstance(payload[-1], dict) else {}
            witness_line = payload.pop() if lines is not None and isinstance(payload, list) and len(
                payload) == 4 else 0
            selected, outcome, observation = payload
        except (ValueError, TypeError):
            pass
        else:
            if (isinstance(selected, list) and all(isinstance(node, str) for node in selected)
                    and isinstance(outcome, str) and outcome in _OUTCOMES
                    and isinstance(observation, str) and (
                        outcome == "setup_error" or
                        (selected == [selector] and completed.returncode == (0 if outcome == "pass" else 1))
                    )):
                if outcome == "setup_error" and observation.startswith(CONSTRUCTION_PREFIX):
                    error_type = observation[len(CONSTRUCTION_PREFIX):].partition(":")[0]
                    _emit(getattr(journal, "emit", None), "witness_construction_error",
                          obligation_id=ident, node_id=selector, revision=revision, error_type=error_type)
                    # A host check that never reached an assertion of its own is a host fault.
                    if __package__:
                        from .kernel_check_validator import record_structural_fault
                    else:
                        from kernel_check_validator import record_structural_fault
                    record_structural_fault(getattr(journal, "emit", None), ident, "construction_error",
                                            f"{error_type} in {selector} at revision {revision}")
                if lines is not None and type(witness_line) is int and witness_line > 0:
                    lines[selector] = witness_line
                if not_raised is not None and facts.get("not_raised") is True:
                    not_raised.add(selector)
                if coroutines is not None and facts.get("coroutine") is True:
                    coroutines.add(selector)
                return tuple(selected), outcome, observation[:_OBSERVATION_LIMIT]
    return (), "setup_error", "WorkspaceError: no valid host observation for selected node"


def _verdict(ident: str, node: str, revision: str, outcome: str, observation: str,
             *, source: str | None = None, not_raised: bool = False,
             coroutine: bool = False) -> WitnessVerdict:
    identity = json.dumps((ident, node, revision, outcome, observation), ensure_ascii=True)
    receipt_id = "witness-receipt:" + hashlib.sha256(identity.encode()).hexdigest()
    return WitnessVerdict(ident, node, revision, outcome, observation, receipt_id, source,
                          not_raised=not_raised, coroutine=coroutine)


def _atom_verdict(verdict: WitnessVerdict, source: Mapping, attempt: int) -> WitnessVerdict:
    identity = json.dumps((verdict.receipt_id, source, attempt), ensure_ascii=True, sort_keys=True)
    return replace(verdict, receipt_id="witness-receipt:" + hashlib.sha256(identity.encode()).hexdigest())


def _authored_source(root: Path, path: str, digest: str) -> bytes | None:
    from kernel_blind_witness import _safe_witness_file

    safe_file = _safe_witness_file(root, path)
    try:
        source = safe_file[0].read_bytes() if safe_file is not None and safe_file[1] == path else None
    except OSError:
        source = None
    return source if source is not None and hashlib.sha256(source).hexdigest() == digest else None


def _frozen_store(root: Path, journal: object, records: Mapping) -> Path:
    """Use run_dir/witness_frozen, or persist a private temp directory for this run.

    The fallback is retained across process exit so its absolute paths remain usable on resume.
    """
    journal = getattr(journal, "_journal", journal)
    run_dir = getattr(journal, "run_dir", None)
    journal_path = getattr(journal, "path", None)
    if run_dir is None and isinstance(journal_path, (str, os.PathLike)):
        run_dir = Path(journal_path).parent
    if isinstance(run_dir, (str, os.PathLike)):
        store = Path(run_dir).resolve() / _FROZEN_KEY
        if store.parent.is_dir() and store.resolve() == store and not store.is_relative_to(root):
            return store
    for row in records.values():
        store = Path(row["frozen"]).parent
        if (store.is_absolute() and store.name == _FROZEN_KEY and store.is_dir()
                and store.resolve() == store and not store.is_relative_to(root)):
            return store
    for candidate in (Path(tempfile.gettempdir()), Path("/tmp")):
        parent = candidate.resolve()
        if not parent.is_relative_to(root):
            return Path(tempfile.mkdtemp(prefix="stateframe-witness-", dir=parent)) / _FROZEN_KEY
    raise OSError("no witness store outside the workspace")


def _freeze_witness(root: Path, state: MutableMapping, journal: object, ident: str,
                    path: str, digest: str, *, authored: bytes | None = None) -> bytes | None:
    """Read a sealed witness or freeze the original bytes if the store lost its copy."""
    records = state.get(_FROZEN_KEY, {})
    record = records.get(ident, {})
    if Path(path).is_absolute():
        return None
    try:
        if record.get("path") == path and record.get("sha256") == digest:
            existing = Path(record["frozen"])
            if (existing.is_absolute() and existing.resolve() == existing
                    and not existing.is_relative_to(root)):
                try:
                    source = existing.read_bytes()
                except FileNotFoundError:
                    pass
                else:
                    return source if hashlib.sha256(source).hexdigest() == digest else None
        source = authored if authored is not None else _authored_source(root, path, digest)
        if source is None:
            return None
        store = _frozen_store(root, journal, records)
        store.mkdir(mode=0o700, exist_ok=True)
        frozen = store / f"{digest}.py"
        with tempfile.NamedTemporaryFile(dir=store) as output:
            output.write(source)
            output.flush()
            os.fsync(output.fileno())
            os.chmod(output.name, 0o400)
            try:
                os.link(output.name, frozen)
            except FileExistsError:
                if frozen.is_symlink() or not frozen.is_file() or frozen.read_bytes() != source:
                    return None
        state.setdefault(_FROZEN_KEY, {})[ident] = {
            "path": path, "sha256": digest, "frozen": str(frozen),
        }
        return source
    except (OSError, RuntimeError, ValueError) as error:
        _LOGGER.warning("Could not freeze witness %s (%s)", ident, type(error).__name__)
        return None


def _execute_file(root: Path, ident: str, path: str, digest: str, revision: str,
                  journal: object, timeout: float, *, use_frozen: bool = False,
                  frozen: bytes | None = None, lines: dict[str, int] | None = None) -> list[WitnessVerdict]:
    source = frozen if use_frozen else _authored_source(root, path, digest)
    if source is None:
        observation = ("frozen witness unavailable" if use_frozen else
                       "WorkspaceError: witness is unavailable or its authored digest changed")
        return [_verdict(ident, f"{path}::test_{ident}_behavior", revision, "setup_error",
                         observation)]
    deadline = time.monotonic() + timeout
    not_raised: set[str] = set()
    coroutines: set[str] = set()

    def run(selector: str) -> tuple[tuple[str, ...], str, str]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return (), "setup_error", "TimeoutError: witness exhausted its time limit"
        verbose = {"lines": lines} if lines is not None else {}
        if use_frozen:
            verbose["frozen"] = source
        return _execute_selector(root, selector, ident, revision, journal, remaining,
                                 not_raised=not_raised, coroutines=coroutines, **verbose)

    verdicts = []
    for selector in _selectors(source, path, ident):
        selected, outcome, observation = run(selector)
        if selected and all(node.startswith(selector + "[") and node.endswith("]") for node in selected):
            for node in dict.fromkeys(selected):
                _, outcome, observation = run(node)
                verdicts.append(_verdict(ident, node, revision, outcome, observation, not_raised=node in not_raised,
                                         coroutine=node in coroutines))
        else:
            verdicts.append(_verdict(ident, selector, revision, outcome, observation,
                                     not_raised=selector in not_raised,
                                     coroutine=selector in coroutines))
    return verdicts


def _execute_atom_node(root: Path, ident: str, node: str, revision: str,
                       journal: object, timeout: float, frozen: bytes | None, *,
                       expand_case: bool = False, retain_product_frame: bool = False) -> WitnessVerdict:
    if frozen is None:
        return _verdict(ident, node, revision, "setup_error", "frozen witness unavailable")
    deadline = time.monotonic() + timeout
    not_raised: set[str] = set()
    coroutines: set[str] = set()
    options = {"not_raised": not_raised, "coroutines": coroutines,
               **({"retain_product_frame": True} if retain_product_frame else {})}
    selected, outcome, observation = _execute_selector(
        root, node, ident, revision, journal, timeout, frozen=frozen, **options)
    verdict = _verdict(ident, node, revision, outcome, observation, not_raised=node in not_raised,
                       coroutine=node in coroutines)
    if (expand_case and len(selected) == 1 and selected[0].startswith(node + "[")
            and selected[0].endswith("]") and not is_construction_defect(verdict)):
        node = selected[0]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _verdict(ident, node, revision, "setup_error", "TimeoutError: pytest node exceeded its time limit")
        _, outcome, observation = _execute_selector(
            root, node, ident, revision, journal, remaining, frozen=frozen, **options)
        return _verdict(ident, node, revision, outcome, observation, not_raised=node in not_raised,
                        coroutine=node in coroutines)
    return verdict


def _freeze_registered_source(root: Path, state: dict, journal: object, ident: str,
                              binding: Mapping, records: Mapping) -> bytes | None:
    path, digest = binding["path"], binding["sha256"]
    if "witness_id" not in binding:
        return _freeze_witness(root, state, journal, ident, path, digest)
    record = records.get(binding["witness_id"])
    if (not isinstance(record, Mapping) or record.get("decomp_atom") != ident
            or record.get("path") != path or record.get("sha256") != digest
            or record.get("status") != "authored" or not isinstance(record.get("source"), str)):
        return None
    authored = record["source"].encode("utf-8")
    if hashlib.sha256(authored).hexdigest() != digest:
        return None
    return _freeze_witness(root, state, journal, ident, path, digest, authored=authored)


def _atom_route(verdict: WitnessVerdict, source: Mapping, *, retry_available: bool,
                calibrated: bool) -> str:
    if is_construction_defect(verdict):
        return "construction"
    if verdict.outcome == "setup_error":
        if retry_available and (workspace_unavailable(verdict) or verdict.observation.startswith("TimeoutError:")):
            return "retry"
    elif source.get("public_basis") and calibrated:
        return verdict.outcome
    return "unresolved"


def _route_atom_verdicts(rows: Sequence[WitnessVerdict], source: Mapping, *, calibrated: bool,
                         retry: Callable[[str], WitnessVerdict],
                         events: list[tuple[WitnessVerdict, str]]) -> list[WitnessVerdict]:
    routed = []
    for verdict in rows:
        route = _atom_route(verdict, source, retry_available=True, calibrated=calibrated)
        verdict = _atom_verdict(verdict, source, 1)
        events.append((verdict, route))
        if route == "retry":
            verdict = retry(verdict.node_id)
            route = _atom_route(verdict, source, retry_available=False, calibrated=calibrated)
            verdict = _atom_verdict(verdict, source, 2)
            events.append((verdict, route))
        if route == "unresolved":
            verdict = replace(verdict, outcome="setup_error", observation="")
        routed.append(verdict)
    return routed


def execute_current(root: Path, state: dict, journal: object,
                    *, timeout: float | None = None,
                    visible_check: Callable[[], bool | VisibleCheckResult] | None = None,
                    visible_recheck: tuple[str, str] | None = None,
                    run_witnesses: bool = True,
                    continue_waiting: bool = False,
                    ) -> tuple[WitnessVerdict, ...]:
    """Execute active witnesses once against the current revision and publish host receipts.

    ``continue_waiting`` marks a new solver step: with the finish panel, checks the time limit
    left out then run on the unchanged tree. A restored step passes False, so it rebuilds the
    request it saved.
    """
    from kernel_blind_witness import (
        WITNESS_PROCESS_TIMEOUT_SECONDS,
        _witness_records,
        witness_paths,
    )

    visible_on = visible_no_break_enabled()
    visible_recheck = visible_recheck if visible_on else None
    witnesses_on = run_witnesses and mode() == "on"
    if not witnesses_on and visible_recheck is None:
        return ()
    routing = decomp_atoms_enabled()
    use_frozen = routing or _decoupled_active()
    previous = state.get(_STATE_KEY, {})
    paths = witness_paths(state) if witnesses_on else {}
    bindings = atom_checks(state) if witnesses_on else {}
    if not paths and not bindings and visible_recheck is None:
        if not visible_on or "visible_no_break" not in state:
            _invalidate_execution(state, use_frozen)
            return ()
        if not previous.get("sources"):
            return current_verdicts(state)
    root = root.resolve()
    revision = visible_recheck[1] if visible_recheck is not None else _tree_revision(root)
    if not revision:
        _invalidate_execution(state, use_frozen)
        return ()
    records = _witness_records(state)
    sources = {
        ident: {"path": path, "sha256": records[ident]["sha256"]}
        for ident, path in paths.items() if isinstance(records[ident], Mapping)
    }
    if bindings:
        bound_paths = {source["path"] for source in bindings.values()}
        sources = {ident: source for ident, source in sources.items() if source["path"] not in bound_paths}
        sources.update(bindings)
    frozen = {
        ident: _freeze_registered_source(root, state, journal, ident, source, records)
        for ident, source in sources.items()
    } if use_frozen else None
    available = {ident: source is not None for ident, source in frozen.items()} if frozen is not None else None
    same_revision = previous.get("revision") == revision and bool(previous.get("decomp_atoms")) == routing
    from kernel_finish_panel import enabled as finish_panel_enabled
    from kernel_witness_bounds import waiting

    first_runs_free = finish_panel_enabled()
    if (visible_recheck is None and same_revision and previous.get("sources") == sources
            and previous.get("frozen_available") == available
            and not (continue_waiting and first_runs_free and waiting(previous, [ident for ident in sources if ident not in bindings]))):
        cached = current_verdicts(state)
        if routing or not any(workspace_unavailable(verdict) for verdict in cached):
            if routing:
                # Checkpoint restores may reuse receipts before this rail has a live root.
                _EXECUTED_ROOTS[id(state)] = root
            return cached
    limit = timeout if timeout is not None else WITNESS_PROCESS_TIMEOUT_SECONDS
    prior_rows = group_by_obligation(current_verdicts(state)) if routing and same_revision else {}
    events: list[tuple[WitnessVerdict, str]] = []
    unrouted: list[WitnessVerdict] = []
    uncalibrated = _uncalibrated_witnesses(root, state, sources, frozen=frozen) if routing else {}
    rows = []
    admission = state.get("testmaker_admission")
    generated = (
        admission["atom_clauses"] if admission and os.environ.get("STATEFRAME_TESTMAKER", "off").strip().lower()
        == "on" else {}
    )
    plan = _revision_plan(root, revision, previous) if visible_recheck is None else None
    earlier = _earlier_rows(previous, sources, available) if plan is not None else {}
    stale: list[WitnessVerdict] = []
    carried: set[str] = set()
    # Focused failing check: verbose runs record the failing witness line per receipt.
    focus_lines = _focus_capture_lines(previous) if use_frozen else None
    focused = _focused_ident(state) if focus_lines is not None else None
    failing = {ident for ident, old in earlier.items()
               if any(row.outcome == "product_red" for row in old)} if first_runs_free else ()
    known_regressions = previous.get("regressed", {}) if first_runs_free else {}
    regressed_idents = {ident for ident, old in earlier.items()
                        if any(row.receipt_id in known_regressions for row in old)}
    order = plan.order(list(sources), first=focused, failing=failing) if plan is not None else list(sources)
    for ident in order:
        source = sources[ident]
        if (ident in prior_rows and previous["sources"].get(ident) == source
                and previous["frozen_available"].get(ident) == available[ident]):
            rows.extend(prior_rows[ident])
            continue
        sealed = frozen[ident] if frozen is not None else None
        if plan is not None and ident not in bindings:
            old = earlier.get(ident, [])
            # Setup failures are not evidence about the product. In particular, a
            # temporary workspace failure must still retry on the same revision.
            if (old and not any(row.outcome == "setup_error" for row in old)
                    and plan.unaffected(ident, source["path"])):
                # Nothing the check can reach changed since it ran: its result still holds.
                plan.note_carried(ident)
                carried.add(ident)
                kept = [replace(_verdict(ident, row.node_id, revision, row.outcome, row.observation,
                                         source=row.source, not_raised=row.not_raised, coroutine=row.coroutine),
                                failure_location=row.failure_location)
                        for row in old]
                if focus_lines is not None:
                    focus_lines.carry(old, kept)
                if routing:
                    unrouted.extend(kept)
                rows.extend(kept)
                continue
            first_run = first_runs_free and plan.never_run(ident)
            reason = plan.admit(first_run=first_run, regressed=ident in regressed_idents)
            if reason is not None:
                # Not run this revision: the last result keeps its own (older) revision.
                plan.note_skipped(ident, reason)
                stale.extend(old)
                continue
            if use_frozen and sealed is None:
                # Admission still records a setup diagnostic, but no file starts.
                plan.note_observed(ident)
            else:
                plan.note_run(ident, counted=not (first_run or ident in regressed_idents))
        expand_case = "witness_id" in source
        trace_options = {"retain_product_frame": True} if ident in generated else {}
        if ident in bindings:
            observed = [_execute_atom_node(root, ident, source["node"], revision, journal, limit, sealed,
                                           expand_case=expand_case, **trace_options)]
        else:
            # Only checks that may take focus run verbose; every other check keeps today's output.
            node_lines: dict[str, int] | None = (
                {} if focus_lines is not None and _may_take_focus(state, ident, source) else None)
            observed = _execute_file(root, ident, source["path"], source["sha256"], revision, journal,
                                     limit, use_frozen=use_frozen, frozen=sealed,
                                     **({"lines": node_lines} if node_lines is not None else {}))
            if node_lines is not None:
                focus_lines.record(observed, node_lines)
        if routing and ident not in bindings:
            # Routing may add, never swallow: a witness without an atom binding keeps the
            # decoupled delivery path unchanged (its product red stays pending).
            unrouted.extend(observed)
        elif routing:
            observed = _route_atom_verdicts(
                observed, source, calibrated=ident not in uncalibrated, events=events,
                retry=lambda node, ident=ident, sealed=sealed, expand_case=expand_case,
                trace_options=trace_options: _execute_atom_node(
                    root, ident, node, revision, journal, limit, sealed, expand_case=expand_case, **trace_options),
            )
        rows.extend(observed)
    if _tree_revision(root) != revision:
        _invalidate_execution(state, use_frozen)
        return ()
    receipts = []
    for verdict in rows:
        fields = _receipt_fields(verdict)
        fields.pop("source")
        receipts.append(fields)
    emitter = getattr(journal, "emit", None)
    product = product_revision(root) if callable(emitter) else ""
    executed_receipts = [fields for fields in receipts if fields["obligation_id"] not in carried]
    for verdict in stale:
        fields = _receipt_fields(verdict)
        fields.pop("source")
        receipts.append(fields)
    advisory = dict(previous.get("advisory", {}))
    passed = dict(previous.get("passed", {}))
    regressed = dict(previous.get("regressed", {}))
    if not routing:
        uncalibrated = _uncalibrated_witnesses(root, state, sources, frozen=frozen)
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
    if routing:
        for verdict in unrouted:
            if verdict.obligation_id not in carried:
                fields = asdict(verdict)
                if not verdict.not_raised:
                    del fields["not_raised"]
                if not verdict.coroutine:
                    del fields["coroutine"]
                _emit(emitter, "witness_executed", **fields, product=product)
        for verdict, route in events:
            fields = _receipt_fields(verdict)
            fields.pop("source")
            if route in {"pass", "product_red"}:
                fields["source_digest"] = sources[verdict.obligation_id]["sha256"]
            _emit(emitter, "witness_executed", **fields, product=product,
                  requirement=str(sources[verdict.obligation_id].get("public_basis", ""))[:400])
            _emit(emitter, "decomp_atom_routed", atom=verdict.obligation_id, node=verdict.node_id,
                  revision=verdict.revision, route=route, receipt=verdict.receipt_id)
    else:
        for fields in executed_receipts:
            _emit(emitter, "witness_executed", **fields, product=product)
    if plan is not None:
        _emit(emitter, plan_event(), **plan.journal_fields(), product=product)
    execution = {
        "revision": revision, "sources": sources,
        "delivered": previous.get("delivered", {}), "receipts": receipts,
        "advisory": advisory, "passed": passed, "regressed": regressed,
    }
    if routing:
        execution["decomp_atoms"] = True
    if plan is not None:
        execution["bounded"] = plan.state(list(sources))
    if focus_lines is not None:
        execution[focus_lines.KEY] = focus_lines.publish(receipts)
    if visible_on and ("visible_no_break" in state or "visible_baseline" in state
                       or "visible_passes" in previous):
        _retain_visible_results(state, previous, execution, rows)
    rechecked = None
    if visible_recheck is not None:
        rechecked = _recheck_visible(root, state, execution, rows, emitter,
                                     visible_recheck, visible_check)
    if use_frozen:
        execution["frozen_available"] = available
        _verify_repairs(rows, revision, previous, execution, emitter, visible_check,
                        rechecked=rechecked, publish_visible="visible_no_break" not in state)
    state[_STATE_KEY] = execution
    _EXECUTED_ROOTS[id(state)] = root
    return tuple(rows)


class _FocusLines:
    """Failing witness line per receipt, kept only while the focused failing check is on."""

    KEY = "witness_lines"

    def __init__(self, previous: Mapping) -> None:
        saved = previous.get(self.KEY) if isinstance(previous, Mapping) else None
        self.previous = dict(saved) if isinstance(saved, Mapping) else {}
        self.lines: dict[str, int] = {}

    def record(self, verdicts: Sequence[WitnessVerdict], node_lines: Mapping[str, int]) -> None:
        for verdict in verdicts:
            line = node_lines.get(verdict.node_id)
            if line:
                self.lines[verdict.receipt_id] = line

    def carry(self, old: Sequence[WitnessVerdict], kept: Sequence[WitnessVerdict]) -> None:
        for before, after in zip(old, kept, strict=True):
            if before.receipt_id in self.previous:
                self.lines[after.receipt_id] = self.previous[before.receipt_id]

    def publish(self, receipts: Sequence[Mapping]) -> dict[str, int]:
        # Rows reused unchanged (skipped by the bounds, or reused at the same revision) keep their line.
        for row in receipts:
            receipt = row.get("receipt_id")
            if receipt not in self.lines and receipt in self.previous:
                self.lines[receipt] = self.previous[receipt]
        live = {row.get("receipt_id") for row in receipts}
        return {receipt: line for receipt, line in sorted(self.lines.items()) if receipt in live}


def _focus_capture_lines(previous: Mapping) -> _FocusLines | None:
    from kernel_focused_red import enabled

    return _FocusLines(previous) if enabled() else None


def _may_take_focus(state: Mapping, ident: str, source: Mapping) -> bool:
    from kernel_focused_red import validator_outcome

    return validator_outcome(state, ident, str(source.get("sha256"))) == "consistent"


def _focused_ident(state: Mapping) -> str | None:
    from kernel_focused_red import focused_id

    return focused_id(state)


def plan_event() -> str:
    from kernel_witness_bounds import EVENT

    return EVENT


def _revision_plan(root: Path, revision: str, previous: Mapping) -> object | None:
    """The bounded-execution plan for this revision, or None when unbounded (the default)."""
    from kernel_witness_bounds import RevisionPlan, bounds, tree_digests

    limits = bounds()
    if limits is None:
        return None
    from kernel_effects import EffectError

    try:
        digests = tree_digests(root)
    except (OSError, EffectError, ValueError) as error:
        _LOGGER.warning("Bounded witness execution unavailable (%s); running every check",
                        type(error).__name__)
        return None
    return RevisionPlan(root, revision, previous, digests, limits)


def _earlier_rows(previous: Mapping, sources: Mapping, available: Mapping | None
                  ) -> dict[str, list[WitnessVerdict]]:
    """Each check's last recorded rows, kept only while its authored source is unchanged."""
    earlier: dict[str, list[WitnessVerdict]] = {}
    old_sources = previous.get("sources", {}) if isinstance(previous, Mapping) else {}
    old_available = previous.get("frozen_available") or {}
    for row in previous.get("receipts", ()) if isinstance(previous, Mapping) else ():
        ident = row.get("obligation_id")
        if (ident not in sources or row.get("source") == _VISIBLE_SOURCE
                or old_sources.get(ident) != sources[ident]
                or (available is not None and old_available.get(ident) != available.get(ident))):
            continue
        earlier.setdefault(ident, []).append(WitnessVerdict(**row))
    return earlier


# Live workspace root per rail state, kept off the checkpointed state so switch-off bytes stay unchanged.
_EXECUTED_ROOTS: dict[int, Path] = {}


def _first_failure_line(observation: str) -> str:
    for line in observation.splitlines():
        line = line.strip()
        if line.startswith("E ") or "Error" in line or "assert" in line:
            return line[:160]
    return observation.strip().splitlines()[0][:160] if observation.strip() else "failed"


def compact_status(state: object) -> str:
    """One line per failing generated check on the current tree; the full observation only for the
    regressed one, else the newest. Empty when nothing fails or the verdicts are stale."""
    if not reds_are_current(state):
        return ""
    # Keep the existing suite summary for ordinary clauses. A returned red
    # becomes visible here only when the scheduler has admitted it.
    reds = _product_reds(state, "status")
    if not reds:
        return ""
    regressed = regressed_receipts(state)
    detailed = next((verdict for verdict in reds if verdict.receipt_id in regressed), reds[-1])
    lines = [f"Generated checks failing on this tree: {len(reds)}"]
    for verdict in reds:
        label = " (previously passing)" if verdict.receipt_id in regressed else ""
        lines.append(f"  FAIL {verdict.node_id}{label}: {_first_failure_line(verdict.observation)}")
    lines.append(f"Detail for {detailed.node_id}:\n{detailed.observation}")
    if note := next(filter(None, map(red_note, reds)), ""):
        names = ", ".join(verdict.node_id for verdict in reds if red_note(verdict))
        lines.append(f"About {names}: {note}")
    return "\n".join(lines)


def regressed_receipts(state: object) -> frozenset[str]:
    """Receipt ids of reds on nodes that passed before."""
    rail = _rail_state(state)
    execution = rail.get(_STATE_KEY) if rail is not None else None
    return frozenset(execution.get("regressed", {})) if isinstance(execution, Mapping) else frozenset()


def own_regressions(state: object) -> frozenset[str]:
    """Receipt ids of failures whose own check passed earlier in the run.

    ``regressed_receipts`` also holds every failure first seen after a change broke one of the
    project's checks. Those checks may never have passed.
    """
    rail = _rail_state(state)
    execution = rail.get(_STATE_KEY) if rail is not None else None
    if not isinstance(execution, Mapping):
        return frozenset()
    regressed, passed = execution.get("regressed", {}), execution.get("passed", {})
    return frozenset(row["receipt_id"] for row in execution.get("receipts", ())
                     if row["receipt_id"] in regressed and row["node_id"] in passed)


def reds_are_current(state: object, *, require_root: bool = False) -> bool:
    """False when the tree changed after the last execution, so its reds name an older revision."""
    rail = _rail_state(state)
    execution = rail.get(_STATE_KEY) if rail is not None else None
    root = _EXECUTED_ROOTS.get(id(rail)) if rail is not None else None
    if root is None and rail is not None:
        admission = _testmaker_admission(rail)
        if require_root or "visible_no_break" in rail or (admission and admission.get("released")):
            root = getattr(getattr(state, "owner", None), "root", None)
    if not isinstance(execution, Mapping) or root is None:
        return not require_root
    return _tree_revision(Path(root)) == execution.get("revision")


def _invalidate_execution(state: dict, use_frozen: bool) -> None:
    if (use_frozen or "visible_no_break" in state) and _STATE_KEY in state:
        # An unavailable tree hides its receipts while retaining delivered reds for a later retry.
        state[_STATE_KEY]["revision"] = ""
    else:
        state.pop(_STATE_KEY, None)


def _receipt_fields(verdict: WitnessVerdict) -> dict[str, object]:
    fields = asdict(verdict)
    if not verdict.failure_location:
        del fields["failure_location"]
    if not verdict.not_raised:
        del fields["not_raised"]
    if not verdict.coroutine:
        del fields["coroutine"]
    return fields


def _visible_verdict(node: str, revision: str, outcome: str,
                     failure: tuple[str, str] = ("", "")) -> WitnessVerdict:
    from kernel_visible_regression import failure_line

    message, location = failure
    observation = _VISIBLE_PASS if outcome == "pass" else failure_line(message) or _VISIBLE_RED
    verdict = _verdict("visible", node, revision, outcome, observation, source=_VISIBLE_SOURCE)
    return replace(verdict, failure_location=location) if location else verdict


def arm_visible_nodes(root: Path, runtime: object, binding: Mapping[str, object],
                      outcomes: Mapping[str, str]) -> None:
    """Record verified passing nodes, including passes in a failing pytest run."""
    passing = {node for node, outcome in outcomes.items() if outcome == "passed"}
    product = binding.get("product_revision")
    if not passing or not isinstance(product, str) or not product:
        return
    revision = _tree_revision(root)
    if not revision:
        return
    state = getattr(runtime, "_blind_witness_state", None)
    if state is None:
        state = runtime._blind_witness_state = {}
    baseline = state.setdefault("visible_no_break", {
        "nodes": [], "product_revision": product, "revision": revision,
    })
    execution = state.get(_STATE_KEY, {})
    if not execution.get("visible_reds") and passing.issuperset(baseline["nodes"]):
        # A normal check already covered the full baseline on this product.
        baseline.update(product_revision=product, revision=revision)
    baseline["nodes"] = sorted(passing.union(baseline["nodes"]))
    passes = execution.get("visible_passes")
    if passes is None:
        passes = baseline.setdefault("pass_receipts", {})
    for node in passing:
        passes[node] = _visible_verdict(node, revision, "pass").receipt_id


def _retain_visible_results(state: dict, previous: dict, execution: dict,
                            rows: list[WitnessVerdict]) -> None:
    baseline = state.get("visible_no_break", {})
    if "visible_passes" in previous:
        execution["visible_passes"] = dict(previous["visible_passes"])
    else:
        revision = baseline.get("revision", execution["revision"])
        execution["visible_passes"] = {
            node: _visible_verdict(node, revision, "pass").receipt_id
            for node in baseline.get("nodes", state.get("visible_baseline", ()))
        }
        execution["visible_passes"].update(baseline.pop("pass_receipts", {}))
    execution["visible_reds"] = dict(previous.get("visible_reds", {}))
    if previous.get("revision") == execution["revision"]:
        # A witness admission can refresh its cache without a product edit.
        for fields in previous["receipts"]:
            if fields.get("source") == _VISIBLE_SOURCE:
                execution["receipts"].append(fields)
                rows.append(WitnessVerdict(**fields))


def _run_visible_check(visible_check: Callable[[], bool | VisibleCheckResult] | None
                       ) -> bool | VisibleCheckResult | None:
    if visible_check is not None:
        try:
            return visible_check()
        except Exception as error:  # noqa: BLE001 - External check failures are advisory.
            _LOGGER.warning("Witness visible check failed to run (%s)", type(error).__name__)
    return None


def _recheck_visible(root: Path, state: dict, execution: dict, rows: list[WitnessVerdict],
                     emitter: object, recheck: tuple[str, str],
                     visible_check: Callable[[], bool | VisibleCheckResult] | None) -> bool:
    product_revision, revision = recheck
    baseline = state["visible_no_break"]
    result = _run_visible_check(visible_check)
    baseline.update(product_revision=product_revision, revision=revision)
    _emit(emitter, "visible_no_break_checked", revision=revision, n_nodes=len(baseline["nodes"]))
    if not isinstance(result, VisibleCheckResult) or _tree_revision(root) != revision:
        return False
    outcomes = {node: result.outcomes[node] for node in baseline["nodes"] if node in result.outcomes}
    n_regressed = sum(status == "failed" and node in execution["visible_passes"]
                      and node not in result.carried_failures
                      for node, status in outcomes.items())
    rows.extend(_publish_visible_results(replace(result, outcomes=outcomes), revision, execution, emitter))
    if n_regressed:
        _emit(emitter, "visible_no_break_regressed", n=n_regressed)
    return result.passed and len(outcomes) == len(baseline["nodes"])


def _publish_visible_results(result: VisibleCheckResult, revision: str, execution: dict,
                             emitter: object) -> list[WitnessVerdict]:
    """Publish a transition once and hold unshipped reds until their outcome is known again."""
    passes = execution["visible_passes"]
    active = execution["visible_reds"]
    rows = []
    for node, outcome in sorted(result.outcomes.items()):
        if outcome == "passed":
            passed = _visible_verdict(node, revision, "pass")
            passes[node] = passed.receipt_id
            if active.pop(node, None) is not None:
                rows.append(passed)
        elif outcome == "failed" and node in result.carried_failures:
            # The current CHECK receipt owns this red. Consume the passing
            # baseline so a still-failing node cannot regress again next edit.
            passes.pop(node, None)
            active.pop(node, None)
        elif outcome == "failed":
            previous = active.get(node)
            prior_pass = passes.pop(node, None)
            if prior_pass is not None or (previous is not None and previous not in execution["delivered"]):
                red = _visible_verdict(node, revision, "product_red", result.failures.get(node, ("", "")))
                regressed = execution["regressed"]
                if prior_pass is not None:
                    execution["delivered"].pop(red.receipt_id, None)
                    _emit(emitter, "witness_regressed", obligation_id=red.obligation_id,
                          node_id=node, prev_receipt=prior_pass, new_receipt=red.receipt_id)
                if prior_pass is not None or red.receipt_id != previous:
                    regressed[red.receipt_id] = prior_pass or regressed[previous]
                    rows.append(red)
                active[node] = red.receipt_id
    for row in rows:
        fields = _receipt_fields(row)
        execution["receipts"].append(fields)
        _emit(emitter, "witness_executed", **fields)
    return rows


def _verify_repairs(rows: list[WitnessVerdict], revision: str, previous: dict,
                    execution: dict, emitter: object,
                    visible_check: Callable[[], bool | VisibleCheckResult] | None, *,
                    rechecked: bool | None, publish_visible: bool) -> None:
    delivered_at = execution["delivered_at"] = dict(previous.get("delivered_at", {}))
    pending = execution["pending_repairs"] = dict(previous.get("pending_repairs", {}))
    visible_checks = execution["visible_checks"] = dict(previous.get("visible_checks", {}))
    if rechecked is not None:
        visible_checks[revision] = rechecked
    visible_regression = previous.get("visible_regression")
    passing = {(row.obligation_id, row.node_id): row for row in rows if row.outcome == "pass"}

    def repaired(red: Mapping) -> WitnessVerdict | None:
        if red["revision"] == revision:
            return None
        source = execution["sources"].get(red["obligation_id"], {})
        if "source_digest" in red and source.get("sha256") != red["source_digest"]:
            return None
        return passing.get((red["obligation_id"], red["node_id"]))

    if revision not in visible_checks and (
        (publish_visible and execution.get("visible_reds"))
        or any(repaired(red) is not None for red in pending.values())
    ):
        result = _run_visible_check(visible_check)
        if isinstance(result, VisibleCheckResult):
            visible_checks[revision] = result.passed
            if publish_visible and "visible_reds" in execution:
                visible_rows = _publish_visible_results(result, revision, execution, emitter)
                passing.update(((row.obligation_id, row.node_id), row)
                               for row in visible_rows if row.outcome == "pass")
                rows.extend(visible_rows)
        else:
            visible_checks[revision] = result
    for receipt, red in tuple(pending.items()):
        passed = repaired(red)
        if passed is None or revision not in visible_checks:
            continue
        verified_at = time.time()
        fields = {
            "obligation_id": passed.obligation_id, "node_id": passed.node_id,
            "red_receipt": receipt, "pass_receipt": passed.receipt_id,
            "delivered_at": delivered_at[receipt], "verified_at": verified_at,
            "wall_s": verified_at - delivered_at[receipt], "visible_passed": visible_checks[revision],
        }
        _emit(emitter, "witness_repair_verified", **fields)
        if visible_checks[revision] is False:
            _emit(emitter, "witness_repair_broke_visible", **fields)
            visible_regression = passed.receipt_id
        del pending[receipt]
    if visible_regression is not None:
        execution["visible_regression"] = visible_regression
        for row in rows:
            if (row.outcome == "product_red" and row.receipt_id not in execution["advisory"]
                    and row.receipt_id not in execution["delivered"]):
                execution["regressed"].setdefault(row.receipt_id, visible_regression)


def _emit(emitter: object, kind: str, **fields: object) -> None:
    if callable(emitter):
        emitter(kind, producer="kernel_witness_execution", dispatch=False, **fields)


def _uncalibrated_witnesses(root: Path, state: Mapping, sources: Mapping[str, Mapping[str, str]],
                            *, frozen: Mapping[str, bytes | None] | None = None) -> dict[str, str]:
    """Obligation id -> reason, for witnesses that never name the clause's symbol."""
    result: dict[str, str] = {}
    for ident, source in sources.items():
        symbols = _clause_symbols(state, ident)
        if frozen is None:
            try:
                text = (root / source["path"]).read_bytes()
            except OSError:
                continue
        else:
            text = frozen[ident]
            if text is None:
                continue
        if not _references_symbol(text, symbols):
            result[ident] = "witness does not reference the clause's named symbol"
    return result
