"""Start advisory test generation and admit ready clauses on the solver thread."""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty
from tempfile import gettempdir
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

from kernel_testmaker_worker import (
    Attempt,
    Completed,
    Failed,
    Provider,
    Refusal,
    Retry,
    Selected,
    Skipped,
    Worker,
)

if TYPE_CHECKING:
    from kernel_red_group import RedEvidence
    from kernel_witness_execution import FrozenAtomPass, WitnessVerdict

Trigger = Literal["green", "done", "limit"]
TESTMAKER_LIVE_CLAUSES = 2
_STALL_REQUESTS = 6
ADMISSION_KEY = "testmaker_admission"
_SHUTDOWN_TIMEOUT = 0.25
_Ready = Attempt | Completed | Failed | Retry | Selected | Skipped
_READY_TYPES = {event.__name__: event for event in (Attempt, Completed, Failed, Retry, Selected, Skipped)}


class _LiveClause(TypedDict):
    group: NotRequired[str]
    outcomes: dict[str, str]
    unchanged_since: int
    deferred_once: bool


class _HeldClause(TypedDict):
    number: int
    records: list[dict[str, object]]
    refusals: list[Refusal]
    reds: NotRequired[dict[str, RedEvidence]]


class _DeferredClause(TypedDict):
    group: NotRequired[str]
    clause: str
    outcomes: dict[str, str]


class _ReleasedClause(TypedDict):
    group: str
    passes: dict[str, FrozenAtomPass]


class _Admission(TypedDict):
    live: dict[str, _LiveClause]
    held: list[_HeldClause]
    deferred: list[_DeferredClause]
    retired: list[str]
    atom_clauses: dict[str, str]
    released: NotRequired[dict[str, _ReleasedClause]]
    delivered_clauses: NotRequired[dict[str, bool]]
    reds: NotRequired[dict[str, RedEvidence]]


@dataclass(slots=True)
class _Run:
    trigger: Trigger
    issue: str
    worker: Worker | None = None

    def __reduce__(self) -> tuple:
        # The rail carries the solver's held results and live slots. The worker
        # and results that never reached a solver boundary belong to this process.
        return _empty_run, ()


def _empty_run() -> None:
    return None


def _journal(state: object, kind: str, trigger: Trigger, **fields: object) -> None:
    with suppress(Exception):
        state.journal.emit(kind, trigger=trigger, dispatch=False, **fields)


def _attempted(state: object) -> set[int]:
    attempted = getattr(state, "_testmaker_attempted", None)
    if attempted is None:
        state._testmaker_attempted = attempted = set()
        if getattr(state, "resume_worker_state", None) is not None:
            records = getattr(state.journal, "records", None)
            if callable(records):
                for row in records():
                    kind = row.get("kind")
                    if kind == "testmaker_started" and row.get("trigger") in {"green", "done", "limit"}:
                        state._testmaker_trigger = row["trigger"]
                    elif kind in {"testmaker_clause_generated", "testmaker_failed"} and type(row.get("clause")) is int:
                        attempted.add(row["clause"])
        admission = _admission_state(state)
        if admission is not None:
            attempted.update(record["number"] for record in admission["held"])
            attempted.update(map(int, admission["atom_clauses"].values()))
    return attempted


def _admission_state(state: object) -> _Admission | None:
    rail = getattr(state, "_blind_witness_state", None)
    return rail.get(ADMISSION_KEY) if rail is not None else None


def _delivered_clauses(state: object, admission: _Admission) -> dict[str, bool]:
    delivered = admission.get("delivered_clauses")
    if delivered is None:
        # Older checkpoints have delivery events but no clause-level history.
        delivered = {}
        records = getattr(getattr(state, "journal", None), "records", None)
        if callable(records):
            for row in records(rebuild=False):
                atom = row.get("obligation_id")
                if row.get("kind") == "witness_red_delivered" and isinstance(atom, str):
                    clause = admission["atom_clauses"].get(atom)
                    if clause is not None:
                        delivered[clause] = True
        admission["delivered_clauses"] = delivered
    return delivered


def mark_clause_delivered(state: object, admission: _Admission, atom: str) -> None:
    """Keep delivery history even when a later revision replaces the witness receipt."""
    clause = admission["atom_clauses"].get(atom)
    if clause is not None:
        _delivered_clauses(state, admission)[clause] = True


def _kept(records: list[dict[str, object]]) -> int:
    return sum(cast(dict[str, object], record["validity"])["kept"] is True for record in records)


def held_atom_count(state: object) -> int:
    """Number of generated reds awaiting their next admission window."""
    admission = _admission_state(state)
    if admission is None:
        return 0
    return (sum(_kept(clause["records"]) for clause in admission["held"])
            + sum(outcome == "product_red" for clause in admission["deferred"]
                  if clause["clause"] not in admission.get("released", {})
                  for outcome in clause["outcomes"].values()))


def _request_count(state: object) -> int:
    return getattr(getattr(state, "decision_budget", None), "model_decisions_used", 0)


def _current(state: object) -> dict[str, WitnessVerdict]:
    from kernel_witness_execution import current_verdicts, reds_are_current

    if not reds_are_current(state):
        return {}
    return {row.obligation_id: row for row in current_verdicts(state) if row.source != "visible_regression"}


def held_clause_failures(state: object) -> list[tuple[str, str]]:
    """Return one representative failing node per queued clause."""
    from kernel_red_group import failure_line

    admission = _admission_state(state)
    if admission is None:
        return []
    rows = []
    for entry in admission["held"]:
        reds = entry.get("reds", {})
        failures = []
        for record in entry["records"]:
            if not cast(dict[str, object], record["validity"])["kept"]:
                continue
            evidence = reds.get(cast(str, record.get("atom_id")))
            if evidence:
                failures.append((evidence["node"], evidence["failure"]))
            elif operands := cast(list[dict[str, str]], record.get("operands")):
                failures.append((operands[0]["symbol"], "failed"))
        if failures:
            rows.append(min(failures))
    deferred = [entry for entry in admission["deferred"] if entry["clause"] not in admission.get("released", {})]
    if deferred:
        current = _current(state)
        for entry in deferred:
            failures = [
                (row.node_id, failure_line(row.observation)) for atom in entry["outcomes"]
                if (row := current.get(atom)) is not None and row.outcome == "product_red"
            ]
            if failures:
                rows.append(min(failures))
    from kernel_issue_order import natural_key

    # Node ids carry obligation numbers (test_W_O10 vs test_W_O2): compare digit runs numerically.
    return sorted(rows, key=lambda row: (natural_key(row[0]), row[1]))


def waiting_regression_failures(state: object) -> list[tuple[str, str]]:
    """Identify valid returned reds waiting for an admission slot without delivering them."""
    from kernel_red_group import failure_line
    from kernel_witness_execution import current_verdicts, released_product_reds

    admission = _admission_state(state)
    if not admission or not admission.get("released"):
        return []
    returns = released_product_reds(state, current_verdicts(state))
    return sorted(
        (row.node_id, failure_line(row.observation)) for atom, row in returns.items()
        if admission["atom_clauses"][atom] not in admission["live"]
    )


def _group_id(clause: str) -> str:
    return f"clause:{clause}"


def _live_groups(admission: _Admission) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for clause, entry in admission["live"].items():
        groups.setdefault(entry.get("group", _group_id(clause)), []).append(clause)
    return groups


def _remember_green_release(state: object, admission: _Admission, clause: str, entry: _LiveClause,
                            current: Mapping[str, WitnessVerdict]) -> None:
    from kernel_witness_execution import frozen_atom_digest, reds_are_current

    passes = {}
    for atom in entry["outcomes"]:
        verdict = current[atom]
        if digest := frozen_atom_digest(state, verdict):
            passes[atom] = {"node_id": verdict.node_id, "source_digest": digest, "revision": verdict.revision}
    if passes and reds_are_current(state, require_root=True):
        admission.setdefault("released", {})[clause] = {
            "group": entry.get("group", _group_id(clause)), "passes": passes,
        }


def _advance_clauses(state: object, run: _Run, admission: _Admission,
                     current: Mapping[str, WitnessVerdict],
                     returns: Mapping[str, dict[str, str]]) -> None:
    from kernel_witness_execution import frozen_atom_digest

    live = admission["live"]
    released = admission.get("released", {})
    requests = _request_count(state)
    outcomes = {atom: row.outcome for atom, row in current.items()}
    # A once-observed atom uses the current tree's trace or its static owner.
    for atom, red in admission.get("reds", {}).items():
        if atom in outcomes:
            red["group"] = ""
    queue = admission["deferred"]
    queue[:] = [entry for entry in queue if entry["clause"] not in released or entry["clause"] in returns]
    for entry in queue:
        clause = entry["clause"]
        if clause in returns:
            entry["outcomes"] = returns[clause]
            continue
        tracked = entry["outcomes"]
        tracked.update((atom, outcomes[atom]) for atom in tracked.keys() & outcomes.keys())
    queued = live.keys() | {entry["clause"] for entry in queue}
    queue.extend({"clause": clause, "group": released[clause]["group"], "outcomes": atoms}
                 for clause, atoms in returns.items() if clause not in queued)
    exact_green = set()
    for entry in released.values():
        for atom, proof in entry["passes"].items():
            verdict = current.get(atom)
            if (verdict is not None and verdict.outcome == "pass" and verdict.node_id == proof["node_id"]
                    and frozen_atom_digest(state, verdict) == proof["source_digest"]):
                proof["revision"] = verdict.revision
                exact_green.add(atom)
    for clauses in _live_groups(admission).values():
        for clause in clauses:
            entry = live[clause]
            tracked = entry["outcomes"]
            updated = (returns.get(clause, {}) if clause in released and current
                       else {atom: outcomes.get(atom, outcome) for atom, outcome in tracked.items()})
            if updated != tracked:
                entry.update(outcomes=updated, unchanged_since=requests)
        since = max(live[clause]["unchanged_since"] for clause in clauses)
        for clause in clauses:
            entry = live[clause]
            entry["unchanged_since"] = since
            if clause in released:
                if current and not entry["outcomes"]:
                    del live[clause]
                    reason = "green" if exact_green.issuperset(released[clause]["passes"]) else "unresolved"
                    _journal(state, "testmaker_clause_released", run.trigger, clause=int(clause), reason=reason)
            elif all(outcomes.get(atom) == "pass" for atom in entry["outcomes"]):
                _remember_green_release(state, admission, clause, entry, current)
                del live[clause]
                _journal(state, "testmaker_clause_released", run.trigger, clause=int(clause), reason="green")


def _roots(atoms: Mapping[str, str], evidence: Mapping[str, RedEvidence],
           current: Mapping[str, WitnessVerdict]) -> set[str]:
    from kernel_red_group import trace_group

    roots = set()
    for atom, outcome in atoms.items():
        if outcome != "product_red":
            continue
        row = current.get(atom)
        red = evidence.get(atom)
        frame = trace_group(row.observation, row.failure_location) if row is not None else ""
        fallback = (red["owner"] if row is not None else red["group"]) if red is not None else ""
        if key := frame or fallback:
            roots.add(key)
    return roots


def _held_roots(entry: _HeldClause) -> set[str]:
    return {key for red in entry.get("reds", {}).values() if (key := red["group"] or red["owner"])}


def _live_roots(admission: _Admission, current: Mapping[str, WitnessVerdict]) -> dict[str, set[str]]:
    live = admission["live"]
    return {
        group: set().union(*(_roots(live[clause]["outcomes"], admission.get("reds", {}), current)
                             for clause in clauses))
        for group, clauses in _live_groups(admission).items()
    }


def _admitted(state: object, run: _Run, admission: _Admission, group: str,
              clauses: list[str]) -> None:
    for clause in clauses:
        outcomes = admission["live"][clause]["outcomes"]
        _journal(state, "testmaker_clause_admitted", run.trigger, clause=int(clause),
                 n=len(outcomes), atom_ids=list(outcomes), group=group,
                 co_admitted=[int(other) for other in clauses if other != clause])


def _activate(state: object, admission: _Admission, group: str,
              clauses: Mapping[str, dict[str, str]], *, deferred_once: bool) -> None:
    live = admission["live"]
    members = _live_groups(admission).get(group, ())
    requests = _request_count(state)
    for clause in members:
        live[clause]["unchanged_since"] = requests
    for clause, outcomes in clauses.items():
        live[clause] = {"group": group, "outcomes": outcomes, "unchanged_since": requests,
                        "deferred_once": deferred_once}


def _readmit_deferred(state: object, run: _Run, admission: _Admission,
                      current: Mapping[str, WitnessVerdict], *, returns_only: bool = False) -> bool:
    from kernel_witness_execution import queue_red_reshow, testmaker_red_was_delivered

    queue = admission["deferred"]
    released = admission.get("released", {})
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for entry in queue:
        clause = entry["clause"]
        groups.setdefault(entry.get("group", _group_id(clause)), {})[clause] = entry["outcomes"]
    promoted = False
    reshow = False
    for group, clauses in groups.items():
        returns = clauses.keys() & released.keys()
        if returns_only and not returns:
            continue
        live = _live_roots(admission, current)
        roots = set().union(*(_roots(atoms, admission.get("reds", {}), current) for atoms in clauses.values()))
        match = next((key for key, keys in live.items() if key == group or keys & roots), "")
        if not match and len(live) >= TESTMAKER_LIVE_CLAUSES:
            continue
        target = match or group
        _activate(state, admission, target, clauses, deferred_once=True)
        queue[:] = [entry for entry in queue if entry["clause"] not in clauses]
        for clause, atoms in clauses.items():
            if clause in returns:
                released[clause]["group"] = target
                _journal(state, "testmaker_clause_readmitted", run.trigger, clause=int(clause),
                         group=target, reason="regression")
                reshow = reshow or any(testmaker_red_was_delivered(state, current[atom]) for atom in atoms)
            else:
                _journal(state, "testmaker_clause_readmitted", run.trigger, clause=int(clause),
                         group=target, cycle=2)
        promoted = True
    if reshow:
        queue_red_reshow(state)
    return promoted


def _register(state: object, run: _Run, scheduling: _Admission, clause: _HeldClause) -> list[str]:
    if not clause["records"]:
        return []
    if any(isinstance(reason, dict) for reason in clause["refusals"]) and not _kept(clause["records"]):
        return []
    from kernel_decomp_atoms import admit_atoms

    rail = getattr(state, "_blind_witness_state", None)
    if rail is None:
        rail = {}
    registered = admit_atoms(rail, clause["records"], {"issue": run.issue}, journal=state.journal).registered
    if registered:
        state._blind_witness_state = rail
        rail[ADMISSION_KEY] = scheduling
        key = str(clause["number"])
        scheduling["atom_clauses"].update(dict.fromkeys(registered, key))
        evidence = clause.get("reds", {})
        scheduling.setdefault("reds", {}).update((atom, evidence[atom].copy()) for atom in registered if atom in evidence)
    return registered


def _capture_baseline(state: object, run: _Run) -> None:
    rail = state._blind_witness_state
    if run.trigger == "green" and "visible_baseline" not in rail:
        capture = rail.pop("visible_baseline_capture", None)
        if capture is not None:
            binding = state.binding()
            if capture["revision"] == [binding.get("product_revision"), binding.get("test_harness_revision")]:
                rail["visible_baseline"] = capture["nodes"]


def _fill_held(state: object, run: _Run, admission: _Admission,
               current: Mapping[str, WitnessVerdict]) -> int:
    queue = admission["held"]
    # Clauses complete in any order; live slots go to them in issue (clause number) order.
    queue.sort(key=lambda entry: int(entry["number"]))
    admitted = 0
    while queue:
        live = _live_roots(admission, current)
        for index, entry in enumerate(queue):
            roots = _held_roots(entry)
            match = next((group for group, keys in live.items() if keys & roots), "")
            if match or len(live) < TESTMAKER_LIVE_CLAUSES or not _kept(entry["records"]):
                break
        else:
            break
        group = match or _group_id(str(entry["number"]))
        roots = set(live.get(group, ()))
        clauses = {}
        while True:
            entry = queue.pop(index)
            try:
                registered = _register(state, run, admission, entry)
            except Exception:  # noqa: BLE001 - an advisory producer cannot interrupt the solver
                _journal(state, "testmaker_failed", run.trigger, reason="TESTMAKER_ERROR")
            else:
                clause = str(entry["number"])
                if registered:
                    clauses[clause] = dict.fromkeys(registered, "product_red")
                    roots.update(_roots(clauses[clause], admission.get("reds", {}), current))
                    admitted += len(registered)
                else:
                    _journal(state, "testmaker_clause_admitted", run.trigger, clause=int(clause),
                             n=0, atom_ids=[], group=_group_id(clause), co_admitted=[])
            index = next((i for i, queued in enumerate(queue) if roots & _held_roots(queued)), -1)
            if not clauses or index < 0:
                break
        if clauses:
            _activate(state, admission, group, clauses, deferred_once=False)
            with suppress(Exception):
                _capture_baseline(state, run)
            _admitted(state, run, admission, group, list(clauses))
    return admitted


def _fill_slots(state: object, run: _Run, admission: _Admission,
                current: Mapping[str, WitnessVerdict]) -> int:
    if admission.get("released"):
        _readmit_deferred(state, run, admission, current, returns_only=True)
    admitted = _fill_held(state, run, admission, current)
    while _readmit_deferred(state, run, admission, current) and admission["held"]:
        admitted += _fill_held(state, run, admission, current)
    return admitted


def _rotate_stalled(state: object, run: _Run, admission: _Admission,
                    current: Mapping[str, WitnessVerdict]) -> int:
    if not (admission["held"] or admission["deferred"]):
        return 0
    live = admission["live"]
    delivered = _delivered_clauses(state, admission)
    cutoff = _request_count(state) - _STALL_REQUESTS
    admitted = 0
    deferred: list[_DeferredClause] = []
    for group, clauses in _live_groups(admission).items():
        if not (admission["held"] or admission["deferred"]):
            break
        # Keep delivered reds and proven returns live, along with their group peers.
        if any(clause in delivered or clause in admission.get("released", {})
               or live[clause]["unchanged_since"] > cutoff for clause in clauses):
            continue
        for clause in clauses:
            entry = live.pop(clause)
            if entry["deferred_once"]:
                admission["retired"].append(clause)
                _journal(state, "testmaker_clause_retired", run.trigger, clause=int(clause))
            else:
                deferred.append({"clause": clause, "group": group, "outcomes": entry["outcomes"]})
                _journal(state, "testmaker_clause_deferred", run.trigger, clause=int(clause))
        admitted += _fill_slots(state, run, admission, current)
    # Only the clauses already waiting at this boundary can trigger rotation.
    admission["deferred"].extend(deferred)
    return admitted


def _ready_events(run: _Run, path: Path | None, replaying: bool) -> list[_Ready]:
    if path is not None and path.is_file():
        batch = json.loads(path.read_bytes())
        return [_READY_TYPES[kind](**fields) for kind, fields in batch["events"]]
    events: list[_Ready] = []
    if replaying or run.worker is None:
        return events
    while True:
        try:
            events.append(run.worker.ready.get_nowait())
        except Empty:
            break
    if events and path is not None:
        from kernel_turn_publication import atomic_file

        path.parent.mkdir(parents=True, exist_ok=True)
        # Freeze which worker results were available before this request.
        # Replay must not race the fresh worker against previously recorded sends.
        batch = {"trigger": run.trigger, "events": [(type(event).__name__, asdict(event)) for event in events]}
        atomic_file(path, json.dumps(batch).encode())
    return events


def drain(state: object, *, run: _Run | None = None, ready_path: Path | None = None,
          replaying: bool = False) -> int:
    """Admit only records that are already available at a solver boundary."""
    run = run or getattr(state, "_testmaker_run", None)
    if run is None:
        return 0
    scheduling = _admission_state(state)
    current: dict[str, WitnessVerdict] = {}
    returns: dict[str, dict[str, str]] = {}
    if scheduling is None:
        scheduling = {"live": {}, "held": [], "deferred": [], "retired": [], "atom_clauses": {},
                      "delivered_clauses": {}, "released": {}}
    else:
        from kernel_witness_execution import released_product_reds

        if scheduling["live"] or scheduling["deferred"] or scheduling.get("released"):
            current = _current(state)
        for atom, verdict in released_product_reds(state, tuple(current.values())).items():
            clause = scheduling["atom_clauses"][atom]
            returns.setdefault(clause, {})[atom] = verdict.outcome
        _advance_clauses(state, run, scheduling, current, returns)
    try:
        events = _ready_events(run, ready_path, replaying)
    except (OSError, ValueError, KeyError, TypeError):
        _journal(state, "testmaker_failed", run.trigger, reason="TESTMAKER_ERROR")
        events = []
    for event in events:
        try:
            if isinstance(event, Completed):
                if event.number in _attempted(state):
                    continue
                _attempted(state).add(event.number)
                for reason in event.refusals:
                    if isinstance(reason, dict):
                        from kernel_decomp_atoms import _refusal

                        _refusal(reason["atom"], "invalid_grounding", state.journal)
                        reason = "ungrounded_expectation"
                    _journal(state, "testmaker_precision_refused", run.trigger, clause=event.number, reason=reason)
                _journal(state, "testmaker_clause_generated", run.trigger, clause=event.number,
                         n=len(event.records) + len(event.refusals))
                kept = _kept(event.records)
                _journal(state, "testmaker_clause_kept", run.trigger, clause=event.number, n=kept)
                scheduling["held"].append({
                    "number": event.number, "records": event.records, "refusals": event.refusals, "reds": event.reds,
                })
            elif isinstance(event, Attempt):
                _journal(state, "testmaker_clause_started", run.trigger, clause=event.number)
            elif isinstance(event, Retry):
                _journal(state, "testmaker_clause_retry", run.trigger, clause=event.number)
            elif isinstance(event, Selected):
                if event.numbers:
                    _journal(state, "testmaker_started", run.trigger,
                             clauses=len(event.numbers), selected=list(event.numbers))
                else:
                    _journal(state, "testmaker_skipped", run.trigger, reason="NO_ELIGIBLE_CLAUSES")
            elif isinstance(event, Skipped):
                _journal(state, "testmaker_skipped", run.trigger, reason=event.reason)
            elif isinstance(event, Failed):
                if event.number is None:
                    _journal(state, "testmaker_failed", run.trigger, reason=event.reason)
                else:
                    _attempted(state).add(event.number)
                    _journal(state, "testmaker_failed", run.trigger, clause=event.number, reason=event.reason)
        except Exception:  # noqa: BLE001 - an advisory producer cannot interrupt the solver
            _journal(state, "testmaker_failed", run.trigger, reason="TESTMAKER_ERROR")
    # Fill free slots and co-admit peers before looking for stalled groups
    # that need to yield a slot. Fresh clauses have priority within each fill.
    admitted = _fill_slots(state, run, scheduling, current)
    return admitted + _rotate_stalled(state, run, scheduling, current)


def finish(state: object) -> None:
    """Stop accepting new work and give the daemon a bounded chance to exit."""
    run = getattr(state, "_testmaker_run", None)
    if run is None or run.worker is None:
        return
    run.worker.stop.set()
    drain(state)
    thread = run.worker.thread
    if thread is not None:
        thread.join(timeout=_SHUTDOWN_TIMEOUT)
    drain(state)
    run.worker = None


def fire(state: object, row: Mapping[str, object], brief: str, root: str | Path, *, trigger: Trigger,
         provider: Callable[[], Provider], max_tokens: str, ready_path: Path | None = None,
         replaying: bool = False) -> int:
    """Drain this boundary and, once per process attempt, start background generation."""
    admitted = drain(state, ready_path=ready_path, replaying=replaying)
    if getattr(state, "_testmaker_run", None) is not None:
        return admitted
    try:
        from kernel_design_clauses import clause_texts
        from kernel_read_first_phase import _subframe_child
        from kernel_requirement_recheck import _green_now

        if _subframe_child(row):
            return admitted
        issue = str(row.get("_bridge_ordinary_brief") or row.get("msg") or brief or "")
        if not clause_texts(issue):
            return admitted
        attempted = _attempted(state)
        previous_trigger = getattr(state, "_testmaker_trigger", None)
        if previous_trigger is None and ready_path is not None and ready_path.is_file():
            previous_trigger = json.loads(ready_path.read_bytes())["trigger"]
        if previous_trigger is not None:
            trigger = previous_trigger
        elif _green_now(state):
            trigger = "green"
        elif trigger == "green":
            return admitted

        state._testmaker_trigger = trigger
        run = _Run(trigger, issue)
        admitted += drain(state, run=run, ready_path=ready_path, replaying=replaying)
        if replaying:
            return admitted
        state._testmaker_run = run
        from kernel_test_python import selected_test_python

        budget = int(max_tokens)
        if budget <= 0:
            raise ValueError("testmaker output budget must be positive")
        workspace = Path(root).resolve()
        python = row.get("python")
        python = python if isinstance(python, str) and python else selected_test_python()
        # The executor also uses the host scratch configuration for each test.
        # Keep that second copy outside the live tree as well.
        scratch_roots = (os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP", "STATEFRAME_HOME"))
        if (any(location and Path(location).resolve().is_relative_to(workspace) for location in scratch_roots)
                or Path(gettempdir()).resolve().is_relative_to(workspace)):
            raise ValueError("testmaker scratch roots must stay outside the live workspace")
        hashes = row.get("original_test_hashes")
        originals = dict(hashes) if isinstance(hashes, Mapping) else None

        call = provider()
        worker = Worker()
        worker.start(workspace, issue, originals, frozenset(attempted), call,
                     trigger=trigger, python=python, max_tokens=budget)
        run.worker = worker
    except Exception:  # noqa: BLE001 - an advisory producer cannot interrupt the solver
        _journal(state, "testmaker_failed", trigger, reason="TESTMAKER_ERROR")
    return admitted
