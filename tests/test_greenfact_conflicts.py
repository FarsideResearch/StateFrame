"""A scope match is insufficient in the presence of current contrary evidence."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from kernel_greenfact import (
    GREENFACT_TEXT_FULL,
    GREENFACT_TEXT_PUBLIC,
    select_greenfact_text,
)

BINDING = {"product_revision": "a", "test_harness_revision": "h", "environment_revision": "env"}
PUBLIC = "tests/test_common.py"
OTHER = "examples/test_optional.py"


def _row(target, code=0, *, binding=BINDING, **fields):
    return {
        "producer": "test_subprocess",
        "selectors": [target],
        "exit_code": code,
        "binding": dict(binding),
        "after_binding": dict(binding),
        "binding_stable": True,
        **fields,
    }


def _claim(root, *rows, current=BINDING):
    (root / "tests").mkdir(exist_ok=True)
    return select_greenfact_text(SimpleNamespace(
        binding=lambda: dict(current),
        owner=SimpleNamespace(root=root),
        required_public_selectors=lambda: [PUBLIC],
        test_receipts=[_row(PUBLIC, binding=current), *rows],
    ))


@pytest.mark.parametrize("scope", ["tests", ".", ""])
@pytest.mark.parametrize("reverse", [True, False])
def test_current_subprocess_failure_limits_claim_in_either_order(tmp_path, scope, reverse):
    rows = [_row(scope), _row(OTHER, 1)]
    if reverse:
        rows.reverse()
    assert _claim(tmp_path, *rows) == GREENFACT_TEXT_PUBLIC


def test_later_pass_at_same_binding_does_not_resolve_conflict(tmp_path):
    assert _claim(tmp_path, _row(".", 1), _row(".")) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row("tests"), _row(OTHER, 1), _row(OTHER)) == GREENFACT_TEXT_PUBLIC


@pytest.mark.parametrize("field", list(BINDING))
def test_only_current_binding_counts(tmp_path, field):
    old = {**BINDING, field: "older"}
    assert _claim(tmp_path, _row(".", binding=old)) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row(OTHER, 1, binding=old), _row(".")) == GREENFACT_TEXT_FULL


@pytest.mark.parametrize("code", [None, False, "0", 2, 4, 5, -9])
def test_unsettled_or_failed_current_check_is_not_all_green(tmp_path, code):
    assert _claim(tmp_path, _row("."), _row(OTHER, code)) == GREENFACT_TEXT_PUBLIC


@pytest.mark.parametrize("fields", [
    {"execution_complete": False},
    {"execution_stop": {"cause": "user_deadline"}},
    {"binding_stable": False},
    {"outcome": "INCOMPLETE"},
    {"outcome": "BEHAVIOR_FAIL"},
])
def test_incomplete_or_contradictory_zero_exit_cannot_certify_scope(tmp_path, fields):
    assert _claim(tmp_path, _row(".", **fields)) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row(OTHER, **fields), _row(".")) == GREENFACT_TEXT_PUBLIC


def test_scope_still_requires_actual_stable_host_pass(tmp_path):
    assert _claim(tmp_path, _row(OTHER)) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row(".", producer="user")) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row(".", binding={}), current={}) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row("tests::filtered[-k=x]")) == GREENFACT_TEXT_PUBLIC
    assert _claim(tmp_path, _row("tests"), _row(OTHER)) == GREENFACT_TEXT_FULL
    assert _claim(tmp_path, _row(".", outcome="UNKNOWN", status="UNKNOWN")) == GREENFACT_TEXT_FULL
    assert _claim(tmp_path, _row(OTHER, 1, after_binding={"product_revision": "past"}),
                  _row(".")) == GREENFACT_TEXT_FULL
