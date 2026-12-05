"""Pin that pytest phase evidence never changes check receipt identity.

The phase fields (failure_phases, counts) drive setup/collection classification
only. Receipt identity decides cache reuse and impacted-suite replay, so the
same execution must keep the same identity with or without them.
"""
from __future__ import annotations

import pytest
from kernel_check_receipts import canonical_identity

_PHASE_FIELDS = {"failure_phases": ["SETUP"], "counts": {"errored": 1, "failed": 0, "passed": 0}}


def _row(execution_id: str, outcome: str, **extra: object) -> dict[str, object]:
    return {"execution_id": execution_id, "receipt_id": f"r-{execution_id}", "outcome": outcome, **extra}


@pytest.mark.parametrize("outcome", ["PASS", "BEHAVIOR_FAIL", "INVALID_CHECK", "INCOMPLETE"])
def test_phase_fields_do_not_enter_canonical_identity(outcome: str) -> None:
    plain = [_row("e1", outcome)]
    with_phases = [_row("e1", outcome, **_PHASE_FIELDS)]

    assert canonical_identity(with_phases) == canonical_identity(plain)


def test_identity_keys_exclude_phase_fields() -> None:
    identity = canonical_identity([_row("e1", "INVALID_CHECK", **_PHASE_FIELDS)])

    assert identity
    assert not set(identity) & set(_PHASE_FIELDS)


def test_mixed_children_identity_ignores_phase_fields() -> None:
    plain = [_row("e1", "PASS"), _row("e2", "INVALID_CHECK")]
    with_phases = [_row("e1", "PASS"), _row("e2", "INVALID_CHECK", **_PHASE_FIELDS)]

    assert canonical_identity(with_phases) == canonical_identity(plain)
