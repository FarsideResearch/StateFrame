"""Reuse automatic pytest outcomes and format public regression evidence."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING

from kernel_wire_string_hygiene import sanitize_text

if TYPE_CHECKING:
    from kernel_witness_execution import VisibleCheckResult, WitnessVerdict

HEADER = "Executed check: these visible tests PASSED before your last edits and FAIL now (regression):"
FAILURE_LIMIT = 200
OUTCOME_RANK = {"passed": 0, "skipped": 1, "failed": 2}
_SIGNATURE_LIMIT = 8
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def failure_line(text: str) -> str:
    """Normalize the first failure line consistently for storage and grouping."""
    text = _ANSI_ESCAPE.sub("", sanitize_text(text)[0]).lstrip()
    first = text.splitlines()[0] if text else ""
    first = "".join(character if character.isprintable() else " " for character in first)
    return " ".join(first.removeprefix("E   ").split())[:FAILURE_LIMIT]


def read_failures(report: Mapping[str, object]) -> dict[str, tuple[str, str]]:
    """Return bounded exception lines and optional repository-relative locations."""
    details = report.get("failures")
    if not isinstance(details, Mapping):
        return {}
    failures = {}
    for node, (message, path, line) in details.items():
        location = sanitize_text(path)[0]
        location = f"{location}:{line}" if location and location.isprintable() and line > 0 else ""
        failures[node] = (failure_line(message), location)
    return failures


def record_automatic_outcomes(baseline: MutableMapping, revision: str, report: Mapping[str, object],
                              receipt: Mapping[str, object]) -> None:
    """Keep exact executed baseline nodes and the CHECK receipts that own their reds."""
    outcomes = report.get("outcomes")
    if not isinstance(outcomes, Mapping):
        return
    cache = baseline.get("automatic")
    if not isinstance(cache, dict) or cache.get("revision") != revision:
        cache = baseline["automatic"] = {"revision": revision, "nodes": {}}
    failures = read_failures(report)
    receipt_id = receipt.get("receipt_id") if receipt.get("outcome") == "BEHAVIOR_FAIL" else None
    for node in set(baseline["nodes"]).intersection(outcomes):
        outcome = outcomes[node]
        prior = cache["nodes"].get(node)
        # AUTO_VERIFY can run overlapping selectors. Keep the most adverse
        # outcome and retain a failing CHECK reference when one exists.
        covered = receipt_id if outcome == "failed" else None
        if prior is None or (not prior[2] and OUTCOME_RANK[outcome] >= OUTCOME_RANK[prior[0]]):
            cache["nodes"][node] = [outcome, failures.get(node), covered]


def recheck_nodes(runtime: object, nodes: Sequence[str], revision: str,
                  rerun: Callable[[Sequence[str]], VisibleCheckResult]) -> VisibleCheckResult:
    """Run the exact nodes AUTO_VERIFY did not observe on this tree."""
    from kernel_witness_execution import VisibleCheckResult

    baseline = getattr(runtime, "_blind_witness_state", {}).get("visible_no_break", {})
    cache = baseline.get("automatic", {})
    if cache.get("revision") != revision:
        return rerun(nodes)
    reused = cache["nodes"]
    remaining = [node for node in nodes if node not in reused]
    result = rerun(remaining) if remaining else VisibleCheckResult(True, {})
    outcomes = dict(result.outcomes)
    failures = dict(result.failures)
    carried = set()
    red_receipts = {
        row.get("receipt_id") for row in getattr(runtime, "host_check_receipts", ())
        if row.get("outcome") == "BEHAVIOR_FAIL"
    }
    for node in nodes:
        if node in reused:
            outcomes[node], failure, receipt_id = reused[node]
            if failure is not None:
                failures[node] = tuple(failure)
            if receipt_id and receipt_id in red_receipts:
                carried.add(node)
    return VisibleCheckResult(
        result.passed and all(outcomes.get(node) == "passed" for node in nodes),
        outcomes, failures, frozenset(carried),
    )


def render(verdicts: Sequence[WitnessVerdict]) -> str:
    """List every node and show at most eight distinct failure signatures."""
    groups: dict[str, list[WitnessVerdict]] = {}
    # Pending receipts are in execution order. The live carrier normally has one tree.
    revisions: dict[str, int] = {}
    for position, verdict in enumerate(verdicts):
        revisions[verdict.revision] = position
        groups.setdefault(failure_line(verdict.observation), []).append(verdict)

    for group in groups.values():
        group.sort(key=lambda verdict: verdict.node_id)
    ordered = sorted(groups.items(), key=lambda item: (
        -max(revisions[verdict.revision] for verdict in item[1]),
        -len(item[1]), item[1][0].node_id,
    ))
    lines = [HEADER, *sorted({verdict.node_id for verdict in verdicts}), ""]
    for signature, group in ordered[:_SIGNATURE_LIMIT]:
        first = group[0]
        item, _, parameters = first.node_id.partition("::")[2].partition("[")
        title = item.replace("::", ".") + ("[" + parameters if parameters else "")
        lines.append(f"________ {title} ________")
        if first.failure_location:
            lines.append(f"{first.failure_location}: in {item.rsplit('::', 1)[-1]}")
        lines.append(f"E   {signature}"[:FAILURE_LIMIT])
        if len(group) > 1:
            lines.append(f"(+{len(group) - 1} more tests with this failure)")
    if len(ordered) > _SIGNATURE_LIMIT:
        lines.append(f"(+{len(ordered) - _SIGNATURE_LIMIT} more failing signatures)")
    return sanitize_text("\n".join(lines))[0]
