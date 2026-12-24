"""Report the generated checks that are failing or unrun on the delivered files.

The engine writes checks from the task text. Its journal records each one and every
result, tagged with a digest of the product files it ran against. Only results on the
delivered files are current. This is reporting: nothing here changes an outcome.
"""
from __future__ import annotations

import json
import logging
import lzma
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from pathlib import Path

from .engine.kernel_journal_store import journal_paths, open_journal
from .redaction import redact_output_text

_LOGGER = logging.getLogger(__name__)
MAX_LISTED = 20
MAX_PRINTED = 10
_MAX_TEXT = 200
# Sort order of the listed states.
_STATES = ("failing", "could not run", "not run")
_OUTCOME_STATE = {"product_red": "failing", "setup_error": "could not run"}
# Said of a listed check without a result on the delivered files whose last real result was a failure.
_FAILED_EARLIER = {"not run": "failed on an earlier version of the code and has not run since",
                   "could not run": "failed on an earlier version of the code and could not run since"}
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# The diagnostic redactor reads "AssertionError: assert 1 == 2" as a setting and masks it,
# so it runs only on lines that could hold a credential.
_CREDENTIAL_HINT = re.compile(r"(?i)(api|access|private)[_-]?key|token|secret|passw|pwd|credential|authorization|cookie|bearer|://|sk-")


def generation_on(environment: Mapping[str, object]) -> bool:
    return any(str(environment.get(name, "")).strip().lower() == "on"
               for name in ("STATEFRAME_SPEC_WITNESSES", "STATEFRAME_TESTMAKER"))


def delivered_revision(root: Path, environment: Mapping[str, object],
                       engine_imports: Callable[[], AbstractContextManager]) -> str | None:
    """The product digest of the tree being delivered, or None when it cannot be read."""
    if not generation_on(environment):
        return None  # no generated checks to bind, so do not scan the tree
    try:
        with engine_imports():
            from kernel_witness_execution import product_revision

            return product_revision(root) or None
    except Exception as error:  # noqa: BLE001 - a report must never fail the delivery
        _LOGGER.warning("Delivered files could not be identified (%s)", type(error).__name__)
        return None


def collect(run_dir: Path, revision: str | None, environment: Mapping[str, object], *,
            provider_sends: int) -> dict[str, object] | None:
    """The summary.json "generated_checks" record, or None when the run generated none."""
    expected = generation_on(environment)
    checks: dict[str, dict] = {}
    try:
        journals = _journals(run_dir)
        for path in journals:
            for event in _events(path):
                _apply(checks, event)
    except (OSError, EOFError, ValueError, TypeError, AttributeError, lzma.LZMAError, RecursionError) as error:
        return _unknown(f"run journal unreadable: {type(error).__name__}") if expected else None
    if not journals and expected and provider_sends:
        return _unknown("run journal missing")
    if not checks:
        return None
    if revision is None:
        return _unknown("delivered files could not be identified")
    rows = [row for ident, check in checks.items() if (row := _row(ident, check, revision)) is not None]
    rows.sort(key=lambda row: (_STATES.index(row["state"]), len(row["check_id"]), row["check_id"]))
    return {"status": "known", "total": len(rows), "omitted": max(0, len(rows) - MAX_LISTED),
            "checks": rows[:MAX_LISTED]}


def terminal_lines(report: object) -> list[str]:
    """The terminal section; empty when there is nothing to review."""
    if not isinstance(report, Mapping):
        return []
    if report.get("status") == "unknown":
        return [f"generated checks: unknown ({report.get('reason')})"]
    checks = report.get("checks")
    if not checks:
        return []
    lines = ["=== generated checks to review ===",
             "These checks were written by a model from the task text and may be wrong. Please review them."]
    for row in checks[:MAX_PRINTED]:
        lines.append(f"  {row['check_id']}  [{row['state']}]  {row['requirement'] or 'requirement not recorded'}")
        if row["failure"]:
            lines.append(f"      {row['failure']}")
        if row.get("failed_earlier") and row["state"] in _FAILED_EARLIER:
            lines.append(f"      {_FAILED_EARLIER[row['state']]}")
    hidden = report["total"] - min(len(checks), MAX_PRINTED)
    if hidden:
        lines.append(f"  and {hidden} more; summary.json lists up to {MAX_LISTED}")
    return lines


def _unknown(reason: str) -> dict[str, object]:
    return {"status": "unknown", "reason": reason}


def _journals(run_dir: Path) -> list[Path]:
    """Archived attempts oldest first, then the current one, so later results win."""
    attempts = sorted((path for path in (run_dir / "attempts").glob("[0-9]*") if path.name.isdigit()),
                      key=lambda path: int(path.name))
    return [journal for root in (*attempts, run_dir)
            for journal in journal_paths(root / "worker" / "measurement-runs")]


def _events(path: Path) -> Iterator[dict]:
    with open_journal(path) as source:
        for line in source:
            event = json.loads(line)
            if isinstance(event, dict):
                yield event


def _check(checks: dict[str, dict], ident: str) -> dict:
    return checks.setdefault(ident, {"requirement": "", "sha256": None, "results": {},
                                     "dropped": None, "retired": False})


def _apply(checks: dict[str, dict], event: Mapping) -> None:
    kind = event.get("kind")
    if kind == "witness_execution_bounded":
        # A carried check was not rerun because nothing it can reach changed.
        for ident in event.get("carried") or ():
            results = checks[ident]["results"] if ident in checks else {}
            if results:
                # Results are kept oldest first, so the last one is the latest.
                results[event.get("product")] = dict(list(results.values())[-1])
        return
    ident = event.get("obligation_id") if kind == "witness_executed" else event.get("id")
    if not isinstance(ident, str) or event.get("source") == "visible_regression":
        return
    if kind == "blind_witness_authored":
        check = _check(checks, ident)
        if check["sha256"] != event.get("sha256"):
            check.update(sha256=event.get("sha256"), results={}, dropped=None, retired=False)
        check["requirement"] = event.get("requirement") or check["requirement"]
    elif kind == "witness_executed":
        check = _check(checks, ident)
        check["requirement"] = check["requirement"] or event.get("requirement") or ""
        results = check["results"]
        nodes = results.pop(event.get("product"), {})
        nodes[event.get("node_id")] = (event.get("outcome"), event.get("observation"))
        results[event.get("product")] = nodes
    elif kind == "blind_witness_dropped" and ident in checks:
        checks[ident]["dropped"] = "not run" if event.get("reason") == "capacity" else "could not run"
    elif kind == "host_check_retired" and ident in checks:
        checks[ident]["retired"] = checks[ident]["sha256"] == event.get("check_sha256")


def _row(ident: str, check: Mapping, revision: str) -> dict[str, object] | None:
    if check["retired"]:
        return None
    nodes = check["results"].get(revision)
    state, failure = check["dropped"] or "not run", ""
    if nodes:
        found = [(_STATES.index(_OUTCOME_STATE[outcome]), str(observation or ""))
                 for outcome, observation in nodes.values() if outcome in _OUTCOME_STATE]
        if not found:
            return None
        rank, failure = min(found, key=lambda item: item[0])
        state = _STATES[rank]
    row = {"check_id": _line(ident), "requirement": _line(check["requirement"]),
           "state": state, "failure": _line(failure)}
    if state in _FAILED_EARLIER and _failed_earlier(check["results"], revision):
        row["failed_earlier"] = True
    return row


def _failed_earlier(results: Mapping[str, Mapping], revision: str) -> bool:
    """Whether a test of this check last failed on other files, with no real result on the delivered ones."""
    last: dict[str, str] = {}
    delivered = results.get(revision, {})
    for nodes in (*(nodes for product, nodes in results.items() if product != revision), delivered):
        last.update({node: outcome for node, (outcome, _) in nodes.items() if outcome in ("pass", "product_red")})
    return "product_red" in last.values()


def _line(value: object) -> str:
    """One bounded printable line with credentials removed."""
    text = _ANSI.sub("", str(value))
    if _CREDENTIAL_HINT.search(text):
        text = redact_output_text(text)
    text = " ".join("".join(char if char.isprintable() else " " for char in text).split())
    return text if len(text) <= _MAX_TEXT else text[:_MAX_TEXT - 3] + "..."
