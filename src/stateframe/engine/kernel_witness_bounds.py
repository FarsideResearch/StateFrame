"""Limit ordinary witness file starts on a tree revision.

The hosted profile enables file-count and elapsed-time limits. Neither interrupts
a running check. Bound test nodes and visible rechecks run separately.

With the finish panel on, a check's first run does not count toward the file limit.
The model may finish on the request that shows the first results, so a check left
waiting then would have been written for nothing. The elapsed-time limit still
holds, and checks that failed last time go before everything but the focused one.
A check that passed earlier in the run and then failed reruns whatever the limits.

The static import graph can carry earlier results for unaffected files. Changes
it cannot attribute make all files eligible. Unobserved files have priority,
then files waiting longest. A deferred result keeps its original revision.
The journal lists runs, carried results and reasons for deferral.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path, PurePosixPath

MAX_RUNS_ENV = "STATEFRAME_WITNESS_MAX_RUNS"
REVISION_BUDGET_ENV = "STATEFRAME_WITNESS_REVISION_BUDGET_S"
EVENT = "witness_execution_bounded"
_STATE = "bounded"
# Files that change how pytest collects or runs every check.
# Tree snapshots kept in the checkpointed state; a check observed on an older tree reruns.
MAX_KEPT_TREES = 8
_GLOBAL_CONFIG = frozenset({"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"})


def _nonnegative(name: str, raw: str, *, integer: bool) -> float:
    text = raw.strip()
    try:
        value = int(text) if integer else float(text)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative number, got {raw!r}") from None
    if value < 0 or (not integer and not math.isfinite(value)):
        raise ValueError(f"{name} must be a non-negative number, got {raw!r}")
    return value


def bounds(environ: Mapping[str, str] | None = None) -> tuple[int, float] | None:
    """(max check files per revision, seconds per revision); 0 means unbounded; None when off."""
    source = os.environ if environ is None else environ
    runs = int(_nonnegative(MAX_RUNS_ENV, source.get(MAX_RUNS_ENV, "0"), integer=True))
    budget = _nonnegative(REVISION_BUDGET_ENV, source.get(REVISION_BUDGET_ENV, "0"), integer=False)
    return None if runs == 0 and budget == 0 else (runs, budget)


def waiting(previous: Mapping[str, object], idents: Sequence[str]) -> bool:
    """True when a check has not run at all yet."""
    saved = previous.get(_STATE)
    observed = saved.get("observed", {}) if isinstance(saved, Mapping) else {}
    return isinstance(saved, Mapping) and any(ident not in observed for ident in idents)


def tree_digests(root: Path) -> dict[str, str]:
    """Short per-path digests of the scanned tree (the same scan as the revision digest)."""
    from kernel_effects import scan_project

    manifest = scan_project(root)
    return {path: hashlib.sha256(json.dumps(asdict(entry), sort_keys=True).encode()).hexdigest()[:16]
            for path, entry in sorted(manifest.items())}


def changed_paths(before: Mapping[str, str], after: Mapping[str, str]) -> frozenset[str]:
    return frozenset(path for path in set(before) | set(after) if before.get(path) != after.get(path))


class RevisionPlan:
    """Decide, per check file, whether to run it, carry its result, or skip it."""

    def __init__(self, root: Path, revision: str, previous: Mapping[str, object],
                 digests: Mapping[str, str], limits: tuple[int, float], *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.root = root
        self.revision = revision
        self.digests = dict(digests)
        self.max_runs, self.budget = limits
        self.clock = clock
        self.started = clock()
        saved = previous.get(_STATE) if isinstance(previous, Mapping) else None
        saved = saved if isinstance(saved, Mapping) else {}
        self.observed: dict[str, list] = {key: list(value) for key, value
                                          in dict(saved.get("observed", {})).items()}
        self.trees: dict[str, dict[str, str]] = {key: dict(value) for key, value
                                                 in dict(saved.get("trees", {})).items()}
        self.sequence = int(saved.get("sequence", 0)) + 1
        self.ran: list[str] = []
        self.uncounted = 0
        self.carried: dict[str, str] = {}
        self.skipped: dict[str, str] = {}
        self._graph = None

    # -- impact -----------------------------------------------------------------
    def _graph_for(self):
        if self._graph is None:
            from kernel_import_graph import build_graph

            self._graph = build_graph(self.root)
        return self._graph

    def unaffected(self, ident: str, path: str) -> bool:
        """True only when no file the check could reach changed since it was observed."""
        seen = self.observed.get(ident)
        before = self.trees.get(seen[0]) if seen else None
        if before is None:
            return False
        touched = changed_paths(before, self.digests)
        if not touched:
            return True
        if path in touched or any(PurePosixPath(item).name in _GLOBAL_CONFIG for item in touched):
            return False
        from kernel_import_graph import impacted_tests

        graph = self._graph_for()
        if path not in set(graph.modules.values()):
            return False
        impacted, approximate = impacted_tests(graph, [path], touched)
        return not approximate and path not in impacted

    # -- ordering and limits ----------------------------------------------------
    def order(self, idents: Sequence[str], *, first: str | None = None,
              failing: Collection[str] = ()) -> list[str]:
        """Never observed first, then the longest unobserved; ties keep their given order.

        ``first`` (the focused failing check) is admitted before every other check, so the
        check the solver is shown is never the one the run cap or time budget skips.
        ``failing`` checks come next, so a known failure is not left without a current result.
        """
        position = {ident: index for index, ident in enumerate(idents)}
        ordered = sorted(idents, key=lambda ident: (
            ident not in failing, ident in self.observed, self.observed.get(ident, [None, 0])[1], position[ident]))
        if first is not None and first in position:
            ordered.remove(first)
            ordered.insert(0, first)
        return ordered

    def never_run(self, ident: str) -> bool:
        return ident not in self.observed

    def admit(self, *, first_run: bool = False, regressed: bool = False) -> str | None:
        """None when one more check file may run now, else the reason it may not.

        A regressed check holds up done, so it is never left without a current result.
        """
        if regressed:
            return None
        if not first_run and self.max_runs and len(self.ran) - self.uncounted >= self.max_runs:
            return "run_cap"
        if self.budget and self.clock() - self.started >= self.budget:
            return "time_budget"
        return None

    def note_run(self, ident: str, *, counted: bool = True) -> None:
        self.ran.append(ident)
        self.uncounted += not counted
        self.note_observed(ident)

    def note_observed(self, ident: str) -> None:
        """Update scheduling age even when an admitted setup diagnostic used no file start."""
        self.observed[ident] = [self.revision, self.sequence]

    def note_carried(self, ident: str) -> None:
        self.carried[ident] = self.observed[ident][0]

    def note_skipped(self, ident: str, reason: str) -> None:
        self.skipped[ident] = reason

    # -- persistence and journal ------------------------------------------------
    def state(self, idents: Sequence[str]) -> dict[str, object]:
        observed = {ident: self.observed[ident] for ident in idents if ident in self.observed}
        trees = dict(self.trees)
        trees[self.revision] = self.digests
        newest: dict[str, int] = {}
        for revision, sequence in observed.values():
            newest[revision] = max(sequence, newest.get(revision, 0))
        keep = sorted(newest, key=lambda revision: newest[revision], reverse=True)[:MAX_KEPT_TREES]
        return {"sequence": self.sequence, "observed": observed,
                "trees": {revision: trees[revision] for revision in sorted(keep) if revision in trees}}

    def journal_fields(self) -> dict[str, object]:
        return {"revision": self.revision, "ran": list(self.ran),
                "carried": dict(self.carried), "skipped": dict(self.skipped),
                "elapsed_s": round(self.clock() - self.started, 3),
                "max_runs": self.max_runs, "budget_s": self.budget}


__all__ = ["EVENT", "MAX_RUNS_ENV", "REVISION_BUDGET_ENV", "RevisionPlan", "bounds",
           "changed_paths", "tree_digests", "waiting"]
