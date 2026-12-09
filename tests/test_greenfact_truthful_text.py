"""GREENFACT claims only what the host ran: the public check, unless a whole-suite run is known green."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import kernel_greenfact
from kernel_greenfact import (
    GREENFACT_FULL_SHA256, GREENFACT_SHA256, GREENFACT_TEXT_FULL, GREENFACT_TEXT_PUBLIC, GREENFACT_TEXTS,
    full_suite_green, greenfact_suffix, maybe_append_greenfact, select_greenfact_text,
)

BINDING = {"product_revision": "rev-1"}
PUBLIC_ID = "tests/test_refunds.py::test_refund_quota"


def _receipt(selector, *, binding=BINDING, exit_code=0, stable=True):
    return {"selector": selector, "selectors": [selector], "exit_code": exit_code, "binding": dict(binding),
            "after_binding": dict(binding), "binding_stable": stable, "producer": "test_subprocess"}


def _runtime(root: Path, receipts):
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_refunds.py").write_text("def test_refund_quota():\n    pass\n")
    return SimpleNamespace(
        owner=SimpleNamespace(root=root, current_step=1), binding=lambda: dict(BINDING),
        required_public_selectors=lambda: [PUBLIC_ID], test_receipts=list(receipts), journal=None)


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setenv("STATEFRAME_GREENFACT", "on")
    monkeypatch.setattr(kernel_greenfact, "_green_revision", lambda _runtime: ("rev-1", None))
    monkeypatch.setattr("kernel_done_deferral.has_open_reds", lambda _runtime: False)
    monkeypatch.setattr("kernel_spec_done.project_completion", lambda _runtime: None)


def test_texts_are_pinned_and_say_what_was_run():
    assert hashlib.sha256(GREENFACT_TEXT_PUBLIC.encode()).hexdigest() == GREENFACT_SHA256
    assert hashlib.sha256(GREENFACT_TEXT_FULL.encode()).hexdigest() == GREENFACT_FULL_SHA256
    assert "The public check passes on the current candidate; other tests in the suite may still fail." in GREENFACT_TEXT_PUBLIC
    assert "All tests pass" not in GREENFACT_TEXT_PUBLIC
    assert GREENFACT_TEXT_FULL.startswith("\n\n[host] All tests pass on the current candidate. ")
    tail = " Calling done now will submit it. Further edits will require re-running tests."
    assert GREENFACT_TEXT_PUBLIC.endswith(tail) and GREENFACT_TEXT_FULL.endswith(tail)
    assert kernel_greenfact.GREENFACT_TEXT == GREENFACT_TEXT_PUBLIC


def test_suffix_helper_recognises_each_variant_only_at_the_end():
    for text in GREENFACT_TEXTS:
        assert greenfact_suffix("body" + text) == text
        assert greenfact_suffix(text + "more") == ""
    assert greenfact_suffix(None) == ""


def test_public_check_only_green_gives_the_scoped_text(tmp_path, armed):
    runtime = _runtime(tmp_path, [_receipt(PUBLIC_ID), _receipt("tests/test_refunds.py")])
    assert full_suite_green(runtime) is False
    messages = [{"role": "user", "content": "Task."}]
    assert maybe_append_greenfact(messages, runtime, request_id="r1") is True
    assert messages[0]["content"] == "Task." + GREENFACT_TEXT_PUBLIC


@pytest.mark.parametrize("selector", ["tests", "tests/", ".", ""])
def test_full_suite_green_gives_the_original_text(tmp_path, armed, selector):
    runtime = _runtime(tmp_path, [_receipt(PUBLIC_ID), _receipt(selector)])
    assert full_suite_green(runtime) is True
    messages = [{"role": "user", "content": "Task."}]
    assert maybe_append_greenfact(messages, runtime, request_id="r1") is True
    assert messages[0]["content"] == "Task." + GREENFACT_TEXT_FULL


@pytest.mark.parametrize("receipt", [
    _receipt("tests", exit_code=1),
    _receipt("tests", stable=False),
    _receipt("tests", binding={"product_revision": "stale"}),
    _receipt("tests::filtered[-k=quota]"),
    _receipt("nowhere"),
])
def test_stale_failing_filtered_or_unknown_runs_never_count_as_full_suite(tmp_path, receipt):
    assert select_greenfact_text(_runtime(tmp_path, [receipt])) == GREENFACT_TEXT_PUBLIC


def test_runtime_without_binding_falls_back_to_the_scoped_text():
    assert select_greenfact_text(SimpleNamespace()) == GREENFACT_TEXT_PUBLIC
    assert select_greenfact_text(None) == GREENFACT_TEXT_PUBLIC


def test_reserved_placeholder_of_the_other_variant_is_swapped(tmp_path, armed):
    runtime = _runtime(tmp_path, [_receipt("tests")])
    messages = [{"role": "user", "content": "Task." + GREENFACT_TEXT_PUBLIC}]
    assert maybe_append_greenfact(messages, runtime, request_id="r2") is True
    assert messages[0]["content"] == "Task." + GREENFACT_TEXT_FULL


def test_a_caller_supplied_greenfact_text_still_counts_with_the_host_variants():
    assert greenfact_suffix("body GREEN", "GREEN") == "GREEN"
    assert greenfact_suffix("body" + GREENFACT_TEXT_FULL, "GREEN") == GREENFACT_TEXT_FULL
    assert greenfact_suffix("body GREEN") == ""


def test_the_two_variants_differ_only_in_the_claim_sentence():
    old, new = (t.split(" Calling done now", 1) for t in (GREENFACT_TEXT_FULL, GREENFACT_TEXT_PUBLIC))
    assert old[1] == new[1]
    assert old[0].replace("All tests pass on the current candidate.",
                          "The public check passes on the current candidate; other tests in the suite may still fail."
                          ) == new[0]
