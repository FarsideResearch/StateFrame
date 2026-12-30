"""Report the generated checks that are failing or unrun on the delivered files.

The engine writes checks from the task text. Its journal records each one and every
result, tagged with a digest of the product files it ran against. Only results on the
delivered files are current. This is reporting: nothing here changes an outcome.
"""
from __future__ import annotations

import hashlib
import json
import logging
import lzma
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from .engine.kernel_journal_store import journal_paths, open_journal
from .redaction import redact_output_text

_LOGGER = logging.getLogger(__name__)
MAX_LISTED = 20
MAX_PRINTED = 10
_MAX_TEXT = 200
MAX_CARRIED = 40
_MAX_CARRIED_PRODUCTS = 20
_MAX_CARRIED_TESTS = 50
# The journal cuts a requirement here, so a longer one cannot be told from another with the same start.
_JOURNAL_REQUIREMENT = 400
_REAL = ("pass", "product_red")
_UNREADABLE = (OSError, EOFError, ValueError, TypeError, AttributeError, lzma.LZMAError, RecursionError)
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
            provider_sends: int, earlier: object = None) -> dict[str, object] | None:
    """The summary.json "generated_checks" record, or None when there is nothing to say.

    ``earlier`` is what a continued run took over from the run before it (see ``failures``).
    """
    checks: dict[str, dict] = {}
    reason, rows = _own_rows(checks, run_dir, revision, environment, provider_sends)
    records, not_carried, incomplete = _taken_over(earlier)
    added = False
    for record in records:
        added = _add_earlier(rows, record, checks, revision) or added
    if reason is None and not checks and not (added or not_carried or incomplete):
        return None
    if added:
        # A check that failed before says more than one that never ran, so it must not be the one left out.
        rows.sort(key=lambda row: (_STATES.index(row["state"]), not row.get("failed_earlier")))
    report: dict[str, object] = {"status": "known"} if reason is None else _unknown(reason)
    if reason is None or added:
        report |= {"total": len(rows), "omitted": max(0, len(rows) - MAX_LISTED), "checks": rows[:MAX_LISTED]}
    if not_carried:
        report["earlier_failures_not_listed"] = not_carried
    if incomplete:
        report["earlier_run_incomplete"] = True
    return report


def failures(run_dir: Path, environment: Mapping[str, object], earlier: object = None) -> dict[str, object]:
    """The failures a run leaves for the run that continues it, or {} when there are none.

    ``checks`` holds at most MAX_CARRIED of them, ``not_carried`` counts the rest, and ``incomplete`` says
    that some records could not be read. ``earlier`` is what this run itself took over.
    """
    checks: dict[str, dict] = {}
    # A killed run can end in a half-written line. That event never completed, so nothing is lost with it.
    journals, error = _read(checks, run_dir, relevant_only=True, torn_end=True)
    records, not_carried, incomplete = _taken_over(earlier)
    if generation_on(environment) and (error or not journals):
        _LOGGER.warning("Generated checks could not be read completely (%s)", error or "no journal")
        incomplete = True
    found = [record for ident, check in checks.items() if (record := _record(ident, check, checks)) is not None]
    found += [left for record in records if (left := _remaining(record, checks)) is not None]
    found.sort(key=lambda record: not record["still_failing"])
    not_carried += sum(record["still_failing"] for record in found[MAX_CARRIED:])
    return {**({"checks": found[:MAX_CARRIED]} if found else {}),
            **({"not_carried": not_carried} if not_carried else {}),
            **({"incomplete": True} if incomplete else {})}


def still_failing(carried: Mapping) -> list[Mapping]:
    """The taken-over checks without a newer result than their failure."""
    return [record for record in carried.get("checks") or () if record["still_failing"]]


def _record(ident: str, check: Mapping, checks: Mapping[str, Mapping]) -> dict[str, object] | None:
    """What the next run must know about a check that failed; None when it never did or was withdrawn."""
    products = [product for product, nodes in check["results"].items() if _red(nodes)]
    if check["retired"] or not products:
        return None
    failure = next(str(observation or "") for product in reversed(products)
                   for outcome, observation in check["results"][product].values() if outcome == "product_red")
    last = _last_results(check["results"])
    failing = [node for node, outcome in last.items() if outcome == "product_red"]
    tests = failing or [node for product in products for node, (outcome, _) in check["results"][product].items()
                        if outcome == "product_red"]
    text = _requirement_id(check["requirement"])
    return {"check_id": _line(ident), "requirement": _line(check["requirement"]), "failure": _line(failure),
            "sha256": check["sha256"], "requirement_sha256": text,
            "same_requirement": sum(_requirement_id(other["requirement"]) == text and not other["retired"]
                                    for other in checks.values()) if text else 0,
            "tests": list(dict.fromkeys(map(_test_name, tests)))[:_MAX_CARRIED_TESTS],
            "products": [product for product in products if isinstance(product, str)][-_MAX_CARRIED_PRODUCTS:],
            "still_failing": bool(failing)}


def _remaining(record: Mapping, checks: Mapping[str, Mapping]) -> dict[str, object] | None:
    """A taken-over failure after this run's own results: what is still open of it, or None.

    The one rule for "a newer result wins", for the summary and for the next run alike. The same check counts
    once every test that failed has a result. Another check for the same requirement counts once it failed
    itself, or passed on files other than those this one failed on: a pass on the very same files only
    contradicts it, and both stay.
    """
    products, open_ = list(record["products"]), record["still_failing"]
    if same := _same_source(record, checks):
        if any(check["retired"] for _, check in same):
            return None
        results = [{_test_name(node): outcome for node, (outcome, _) in nodes.items() if outcome in _REAL}
                   for _, check in same for nodes in check["results"].values()]
        ran = {test for nodes in results for test in nodes}
        open_ = open_ and not set(record["tests"]) <= ran
        products = [product for product in products if not any(
            set(record["tests"]) <= {_test_name(node) for node, (outcome, _) in check["results"].get(product, {}).items()
                                     if outcome in _REAL} for _, check in same)]
    else:
        versions = [check for check in checks.values() if not check["retired"] and record["requirement_sha256"]
                    and _requirement_id(check["requirement"]) == record["requirement_sha256"]]
        # With several checks for one text it is not known which replaces which, so all of them must have answered.
        if versions and len(versions) >= record["same_requirement"]:
            open_ = open_ and not all(_answers(check["results"], record["products"]) for check in versions)
            products = [product for product in products
                        if not any(_red(check["results"].get(product, {})) for check in versions)]
    return {**record, "still_failing": open_, "products": products} if open_ or products else None


def _answers(results: Mapping[str, Mapping], failed_on: Sequence[str]) -> bool:
    if any(_red(nodes) for nodes in results.values()):
        return True  # its own failure is reported from here on
    seen = {node for nodes in results.values() for node in nodes}
    passed = {node for product, nodes in results.items() if product not in failed_on
              for node, (outcome, _) in nodes.items() if outcome == "pass"}
    return bool(seen) and seen <= passed


def _same_source(record: Mapping, checks: Mapping[str, Mapping]) -> list[tuple[str, Mapping]]:
    return [(ident, check) for ident, check in checks.items()
            if record["sha256"] is not None and check["sha256"] == record["sha256"]]


def _add_earlier(rows: list[dict[str, object]], record: Mapping, checks: Mapping[str, Mapping],
                 revision: str | None) -> bool:
    """Put a taken-over failure into the rows, unless this run has a newer answer for it."""
    left = _remaining(record, checks)
    if left is None:
        return False
    here = revision is not None and revision in left["products"]
    if not here and not left["still_failing"]:
        return False
    if not here:
        same = {_line(ident) for ident, _ in _same_source(record, checks)}
        for row in rows:
            if row["check_id"] in same and row["state"] in _FAILED_EARLIER:
                row["failed_earlier"] = True  # the same check is listed already; it only lacks its history
                return True
    rows.append({"check_id": record["check_id"], "requirement": record["requirement"],
                 "state": "failing" if here else "not run", "failure": record["failure"] if here else "",
                 "earlier_run": True, **({} if here else {"failed_earlier": True})})
    return True


def _taken_over(earlier: object) -> tuple[list[dict[str, object]], int, bool]:
    """The usable records, the count of further failures, and whether anything is missing or damaged."""
    if not earlier:
        return [], 0, False
    if not isinstance(earlier, Mapping):
        return [], 0, True
    listed, count = earlier.get("checks", ()), earlier.get("not_carried", 0)
    damaged = bool(earlier.get("incomplete"))
    if not isinstance(listed, (list, tuple)):
        listed, damaged = (), True
    if type(count) is not int or count < 0:
        count, damaged = 0, True
    records = [record for entry in listed if (record := _usable(entry)) is not None]
    return records[:MAX_CARRIED], count, damaged or len(records) < len(listed)


def _usable(entry: object) -> dict[str, object] | None:
    """A record with every field in its expected type; a damaged one must never stop a run or a resume."""
    if not isinstance(entry, Mapping):
        return None
    texts = {name: entry.get(name) for name in ("check_id", "requirement", "failure")}
    digests = {name: entry.get(name) for name in ("sha256", "requirement_sha256")}
    lists = {name: entry.get(name) for name in ("tests", "products")}
    if (not all(isinstance(value, str) for value in texts.values()) or not texts["check_id"]
            or not all(value is None or isinstance(value, str) for value in digests.values())
            or not all(isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)
                       for value in lists.values())
            or not lists["tests"] or type(entry.get("same_requirement")) is not int
            or type(entry.get("still_failing")) is not bool):
        return None
    return {**{name: _line(value) for name, value in texts.items()}, **digests,
            **{name: list(value) for name, value in lists.items()},
            "same_requirement": entry["same_requirement"], "still_failing": entry["still_failing"]}


def _requirement_id(text: object) -> str | None:
    """Identifies a requirement by its whole recorded text; None when that text may have been cut."""
    if not isinstance(text, str) or not text.strip() or len(text) >= _JOURNAL_REQUIREMENT:
        return None
    return hashlib.sha256(" ".join(text.split()).encode("utf-8", "surrogatepass")).hexdigest()


def _test_name(node: object) -> str:
    """The test without its file, which is named after the check's id in that run."""
    return str(node).partition("::")[2] or str(node)


def _red(nodes: Mapping) -> bool:
    return any(outcome == "product_red" for outcome, _ in nodes.values())


def _own_rows(checks: dict[str, dict], run_dir: Path, revision: str | None, environment: Mapping[str, object],
              provider_sends: int) -> tuple[str | None, list[dict[str, object]]]:
    """Why this run's own checks are unknown, or their rows; fills ``checks``."""
    expected = generation_on(environment)
    journals, error = _read(checks, run_dir)
    if error is not None:
        return f"run journal unreadable: {error}" if expected else None, []
    if not journals and expected and provider_sends:
        return "run journal missing", []
    if checks and revision is None:
        return "delivered files could not be identified", []
    rows = [row for ident, check in checks.items() if (row := _row(ident, check, revision)) is not None]
    rows.sort(key=lambda row: (_STATES.index(row["state"]), len(row["check_id"]), row["check_id"]))
    return None, rows


def terminal_lines(report: object) -> list[str]:
    """The terminal section; empty when there is nothing to review."""
    if not isinstance(report, Mapping):
        return []
    unknown = ([f"generated checks: unknown ({report.get('reason')})"] if report.get("status") == "unknown" else [])
    checks = report.get("checks") or []
    notes = []
    if count := report.get("earlier_failures_not_listed"):
        notes.append(f"  and {count} more failed in the run before; their details were not kept")
    if report.get("earlier_run_incomplete"):
        notes.append("  some records of the run before could not be read, so a check that failed there may be missing")
    if not checks and not notes:
        return unknown
    lines = [*unknown, "=== generated checks to review ===",
             "These checks were written by a model from the task text and may be wrong. Please review them."]
    for row in checks[:MAX_PRINTED]:
        origin = " of the run before" if row.get("earlier_run") else ""
        lines.append(f"  {row['check_id']}{origin}  [{row['state']}]  {row['requirement'] or 'requirement not recorded'}")
        if row["failure"]:
            lines.append(f"      {row['failure']}")
        if row.get("failed_earlier") and row["state"] in _FAILED_EARLIER:
            lines.append(f"      {_FAILED_EARLIER[row['state']]}")
    hidden = report.get("total", 0) - min(len(checks), MAX_PRINTED)
    if hidden:
        lines.append(f"  and {hidden} more; summary.json lists up to {MAX_LISTED}")
    return lines + notes


def _unknown(reason: str) -> dict[str, object]:
    return {"status": "unknown", "reason": reason}


def _journals(run_dir: Path) -> list[Path]:
    """Archived attempts oldest first, then the current one, so later results win."""
    attempts = sorted((path for path in (run_dir / "attempts").glob("[0-9]*") if path.name.isdigit()),
                      key=lambda path: int(path.name))
    return [journal for root in (*attempts, run_dir)
            for journal in journal_paths(root / "worker" / "measurement-runs")]


def _read(checks: dict[str, dict], run_dir: Path, *, relevant_only: bool = False,
          torn_end: bool = False) -> tuple[list[Path], str | None]:
    """Apply every readable event to ``checks``; the journals, and the first error's name if something was not readable.

    Each journal and each line stands alone, so damage in one never hides a newer result in another.
    """
    first: str | None = None
    try:
        journals = _journals(run_dir)
    except OSError as error:
        return [], type(error).__name__
    for path in journals:
        try:
            with open_journal(path, binary=True) as source:
                for line in source:
                    if relevant_only and b"witness" not in line and b"host_check_retired" not in line:
                        continue  # a long journal holds few of these, and parsing the rest would slow a resume down
                    try:
                        event = json.loads(line.decode("utf-8"))
                        if isinstance(event, dict):
                            _apply(checks, event)
                    except _UNREADABLE as error:
                        if not (torn_end and not line.endswith(b"\n")):
                            first = first or type(error).__name__
        except _UNREADABLE as error:
            first = first or type(error).__name__
    return journals, first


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
    others = {product: nodes for product, nodes in results.items() if product != revision}
    return "product_red" in _last_results({**others, revision: results.get(revision, {})}).values()


def _last_results(results: Mapping[str, Mapping]) -> dict[str, str]:
    """Each test's last real outcome; results are kept oldest first."""
    last: dict[str, str] = {}
    for nodes in results.values():
        last.update({node: outcome for node, (outcome, _) in nodes.items() if outcome in _REAL})
    return last


def _line(value: object) -> str:
    """One bounded printable line with credentials removed."""
    text = _ANSI.sub("", str(value))
    if _CREDENTIAL_HINT.search(text):
        text = redact_output_text(text)
    text = " ".join("".join(char if char.isprintable() else " " for char in text).split())
    return text if len(text) <= _MAX_TEXT else text[:_MAX_TEXT - 3] + "..."
