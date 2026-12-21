"""Host wiring for no-check task acceptance (check_source "acceptance").

The runner calls three steps:

- ``scope_switch`` at prepare: the profile switch STATEFRAME_TASK_ACCEPTANCE reaches the
  engine as "on" only for a generic run with check_source "none" (so the engine's one
  self-review turn is limited to acceptance runs) and "off" for every other run;
- ``prepare`` at prepare: extracts items from the public brief, writes acceptance.jsonl
  in the run dir and journals a ``task_acceptance`` event;
- ``settle`` at settle: runs host items against an isolated copy of the candidate,
  bound to the candidate digest, and returns the tests_after record plus the summary.

Attested items are never counted as host-verified and the summary labels them
"attested (model self-review, not host-verified)".
"""
from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path

from .engine import kernel_task_acceptance as acceptance
from .engine.kernel_mutate_records import Journal

LEDGER = "acceptance.jsonl"
REVIEW_EVENT = "task_acceptance_review"
SOURCE = "acceptance"
_SKIP_COPY = shutil.ignore_patterns(".git")


def applies(check_source: str | None, runner_kind: str | None) -> bool:
    return check_source == "none" and runner_kind == "generic"


def scope_switch(environment: MutableMapping[str, str], sources: MutableMapping[str, str],
                 check_source: str | None, runner_kind: str | None) -> bool:
    """Keep the profile value only for no-check generic runs; return whether acceptance is on."""
    configured = acceptance.enabled(environment)
    active = configured and applies(check_source, runner_kind)
    if configured and not active:
        environment[acceptance.SWITCH] = "off"
        sources[acceptance.SWITCH] = "runner:task-acceptance-needs-no-check"
    return active


def _items(row: Mapping[str, object]) -> tuple[list[acceptance.AcceptanceItem], dict[str, object] | None]:
    files = row.get("files")
    return acceptance.extract_acceptance_with_coverage(
        str(row.get("msg") or ""), sorted(files) if isinstance(files, Mapping) else [])


def _append(run_dir: Path, records: Iterable[Mapping[str, object]]) -> None:
    with (run_dir / LEDGER).open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def prepare(run_dir: Path, row: Mapping[str, object]) -> list[acceptance.AcceptanceItem]:
    """Extract, persist and journal the run's acceptance items (deterministic from the brief)."""
    items, coverage = _items(row)
    _append(run_dir, ({"schema": acceptance.SCHEMA, "phase": "prepare", **item.as_dict()}
                      for item in items))
    if coverage is not None:
        _append(run_dir, ({"schema": acceptance.COVERAGE_SCHEMA, "phase": "prepare_coverage",
                          "host_coverage": coverage},))
    Journal(run_dir).append(
        "task_acceptance", phase="prepare", items=len(items),
        host=sum(1 for item in items if item.verify == "host"),
        attested=sum(1 for item in items if item.verify == "attested"),
        commands=sum(1 for item in items if item.kind == "command_ok"),
        **({"host_coverage": coverage} if coverage is not None else {}))
    return items


def review_marks(run_dir: Path) -> dict[str, dict[str, object]]:
    """The model's self-review marks for attested items, read from the engine journal."""
    from .engine.kernel_journal_store import journal_paths, open_journal

    marks: dict[str, dict[str, object]] = {}
    for path in journal_paths(run_dir / "worker" / "measurement-runs"):
        try:
            with open_journal(path) as source:
                for line in source:
                    record = json.loads(line)
                    if record.get("kind") != REVIEW_EVENT or not isinstance(record.get("marks"), dict):
                        continue
                    for item_id, mark in record["marks"].items():
                        if isinstance(mark, dict):
                            marks[str(item_id)] = {"met": mark.get("met") is True,
                                                   "note": str(mark.get("note") or "")[:400]}
        except (OSError, UnicodeError, ValueError):
            continue
    return marks


def _isolated_results(items: Sequence[acceptance.AcceptanceItem], root: Path,
                      changed: Iterable[str],
                      run_command: acceptance.CommandRunner | None) -> list[dict[str, object]]:
    with tempfile.TemporaryDirectory(prefix="stateframe-acceptance-") as scratch:
        copy = Path(scratch) / "candidate"
        shutil.copytree(root, copy, symlinks=True, ignore=_SKIP_COPY)
        return acceptance.verify_host(items, copy, changed, run_command=run_command)


def settle(run_dir: Path, row: Mapping[str, object], root: Path, changed: Iterable[str], *,
           digest: str, current_digest: Callable[[], str | None],
           run_command: acceptance.CommandRunner | None) -> tuple[dict[str, object] | None,
                                                                   dict[str, object]]:
    """Verify host items on an isolated copy; return (tests_after or None, summary block)."""
    items, coverage = _items(row)
    by_id = {item.id: item for item in items}
    try:
        results = _isolated_results(items, root, changed, run_command)
    except (OSError, shutil.Error) as error:
        results = [{"id": item.id, "kind": item.kind,
                    "passed": False if item.verify == "host" else None,
                    "detail": f"unverified: isolated copy failed ({type(error).__name__})"}
                   for item in items]
    bound = current_digest() == digest
    if not bound:
        for row_result in results:
            if row_result["passed"] is not None:
                row_result.update(passed=False, detail="unverified: candidate changed during checks")
    marks = review_marks(run_dir)
    rows = []
    for result in results:
        item = by_id.get(str(result["id"]))
        record = {**(item.as_dict() if item else {"id": result["id"], "kind": result["kind"],
                                                    "verify": "host", "path": result.get("path"),
                                                    "label": acceptance.HOST_LABEL}),
                  "passed": result["passed"], "detail": result["detail"]}
        if record.get("verify") == "attested":
            record["self_review"] = marks.get(str(result["id"]), {"met": None, "note": "not reviewed"})
        rows.append(record)
    counts = acceptance.summarize(results)
    _append(run_dir, ({"schema": acceptance.SCHEMA, "phase": "settle", "candidate_sha256": digest,
                       **record} for record in rows))
    summary = {**counts, "items": rows}
    if coverage is not None:
        coverage = {**coverage, "candidate_sha256": digest}
        summary["host_coverage"] = coverage
        _append(run_dir, ({"schema": acceptance.COVERAGE_SCHEMA, "phase": "settle_coverage",
                          "candidate_sha256": digest, "host_coverage": coverage},))
    Journal(run_dir).append("task_acceptance", phase="settle", candidate_sha256=digest, **counts,
                            **({"host_coverage": coverage} if coverage is not None else {}))
    if not counts["host_total"] and coverage is None:
        # Zero host items is "not_run", never "pass".
        return None, summary
    failed = not bound or counts["host_passed"] < counts["host_total"]
    incomplete = coverage is not None and not failed
    passed = not failed and not incomplete
    after = {"command": "task acceptance", "exit_code": None if incomplete else 0 if passed else 1,
             "passed": passed, "execution_complete": not incomplete, "candidate_sha256": digest,
             "tail": render(summary)}
    if incomplete:
        after["termination_reason"] = acceptance.HOST_COVERAGE_LIMIT
    return after, summary


def render(summary: Mapping[str, object]) -> str:
    """Human tail for tests-after.txt: one line per item, attested items labelled as such."""
    lines = [acceptance.verification_text(summary)]
    for item in summary.get("items") or ():
        if not isinstance(item, Mapping):
            continue
        state = ("PASS" if item.get("passed") is True else "FAIL" if item.get("passed") is False
                 else "ATTESTED")
        subject = item.get("command") or item.get("path") or item.get("text") or ""
        detail = f" ({item['detail']})" if item.get("detail") and item.get("passed") is False else ""
        lines.append(f"{state} {item.get('id')} {item.get('kind')}: {str(subject)[:160]}{detail}")
    return "\n".join(lines) + "\n"


__all__ = ["LEDGER", "render", "REVIEW_EVENT", "SOURCE", "applies", "prepare", "review_marks",
           "scope_switch", "settle"]
