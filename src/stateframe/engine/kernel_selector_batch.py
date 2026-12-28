"""Bind an interrupted multi-selector action to its actual host executions.

The digest covers the exact ordered member receipts observed during this action.
Its only use is to establish that no execution is outstanding. It supplies no
passing evidence, selector coverage, revalidation or completion authority.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from kernel_check_receipts import _execution_receipt_id
from kernel_check_watchdog import execution_stop_outcome, validate_execution_stop
from kernel_measurement import digest
from kernel_public_evidence import check_selectors


def _one(row: Mapping, key: str) -> str | None:
    values = row.get(key)
    if isinstance(values, (list, tuple)) and len(values) == 1:
        value = values[0]
        if isinstance(value, str) and value.strip() == value and value:
            return value
    return None


def _batch(rows: Sequence[Mapping], *, wrapped: bool = False) -> tuple[tuple[int, ...], str] | None:
    """Require distinct, ordered, resolved members: passes and at least one clean stop."""
    if len(rows) < 2:
        return None
    seen = (set(), set(), set(), set())
    members = []
    codes = []
    last = 0
    for row in rows:
        if not isinstance(row, Mapping):
            return None
        selector = _one(row, "selectors")
        fields = (selector, _one(row, "canonical_check_execution_ids"),
                  _one(row, "canonical_check_receipt_ids"), row.get("event_id"))
        for value, used in zip(fields, seen, strict=True):
            if not isinstance(value, str) or not value.strip() or value in used:
                return None
            used.add(value)
        if fields[2] != _execution_receipt_id(fields[1]):
            return None
        integrity = row.get("test_integrity")
        if integrity is not None and (
                not isinstance(integrity, Mapping)
                or str(integrity.get("status", "")).upper() not in {"PASS", "CLEAN", "OK"}):
            return None
        seq = row.get("sequence")
        code = row.get("exit_code")
        if (type(seq) is not int or seq <= last or type(code) is not int
                # Explicit runtime wrappers add kind=test and a canonical outcome.
                # Settlement below always checks the original subprocess rows.
                or not (row.get("kind") == "test_subprocess_completed"
                        or wrapped and row.get("kind") == "test")
                or row.get("producer") != "test_subprocess"
                or selector != _one(row, "selector_scope")
                or row.get("binding_stable") is not True
                or row.get("replay_green_injected")):
            return None
        last = seq
        try:
            stop = validate_execution_stop(row.get("execution_stop"))
        except (TypeError, ValueError, OverflowError):
            return None
        if stop is None:
            if (code != 0 or row.get("execution_complete", True) is not True
                    or row.get("termination_reason") is not None):
                return None
            codes.append(0)
        else:
            if (stop["scope"] != "check" or stop["cleanup_ok"] is not True
                    or row.get("execution_complete") is not False
                    or (not wrapped and row.get("outcome") != execution_stop_outcome(stop))
                    or row.get("termination_reason") != stop["cause"]):
                return None
            codes.append(-1)
        members.append((fields, seq, code, stop))
    if -1 not in codes:
        return None
    return tuple(codes), digest({"stopped_selector_batch": members})


def stopped_batch(runtime: object, first: int, root: Path, selectors: Sequence[str],
                  codes: tuple[int, ...] | None) -> tuple[tuple[int, ...] | None, str | None]:
    """Bind only one host execution per requested selector, including nested runs."""
    receipts = getattr(runtime, "test_receipts", ()) or ()
    if len(selectors) < 2 or first < 0 or len(receipts) - first != len(selectors):
        return codes, None
    rows = tuple(receipts[i] for i in range(first, len(receipts)))
    checked = _batch(rows, wrapped=True)
    if checked is None:
        return codes, None
    actual, reference = checked
    if codes is not None and (any(type(code) is not int for code in codes) or actual != codes):
        return codes, None
    try:
        normalized = check_selectors(root, list(selectors))
    except (OSError, ValueError, RuntimeError):
        return codes, None
    if len(set(normalized)) != len(selectors):
        return codes, None
    for requested, resolved, observed, code in zip(selectors, normalized, rows, actual, strict=True):
        # The success producer normalizes paths. A stop records its explicit selector.
        expected = requested if code == -1 else resolved
        if expected != _one(observed, "selectors"):
            return codes, None
    return actual, reference


def stopped_batch_matches(tests: Sequence[Mapping], receipt_event: Mapping,
                          current: Mapping) -> bool:
    """Validate again from the journal, without executing or re-observing any member."""
    checked = _batch(tests)
    if checked is None:
        return False
    receipt = receipt_event["receipt"]
    if (receipt.get("test_batch_sha256") != checked[1]
            or receipt_event["sequence"] <= tests[-1]["sequence"]):
        return False
    for test in tests:
        if (test.get("binding") != current or test.get("after_binding") != current
                or (test.get("execution_stop") is None and test.get("outcome") not in (None, "PASS"))):
            return False
    return True
