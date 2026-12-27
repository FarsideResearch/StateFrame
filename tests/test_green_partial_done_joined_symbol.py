"""Ordinary finish keeps file coverage separate from an independent symbol edit."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from joined_row_fixture import production_joined_row
from kernel_done_is_submit_authority import request_submission
from kernel_green_partial_done import compile_contract
from kernel_spec_obligations import applicable
from stateframe.engine.probes.react_repair import _bind_partial_done_coverage

FIRST_PATH = "cards/title.py"
OWNER_PATH = "cards/render.py"
OTHER_PATH = "cards/optional.py"
FIRST = f"Update {FIRST_PATH}"
SOURCES = {
    FIRST_PATH: "TITLE = 'Photo cards'\n",
    OWNER_PATH: "def paint_card(): return ''\n",
}


def _bind(tmp_path, monkeypatch, brief, *, sources=None, omitted=()):
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    sources = SOURCES if sources is None else sources
    for root in (parent, worker):
        for path, text in sources.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            changed = root == worker and path == OWNER_PATH
            target.write_text(text + ("# changed\n" if changed else ""), encoding="utf-8")
    declared = {path: text for path, text in sources.items() if path not in omitted}
    authority = {"editable_paths": list(declared)}
    runtime = SimpleNamespace(edit_contract={"edit_authority": authority})
    fileset = SimpleNamespace(parent=declared, public_tests={})

    def unexpected_read(path):
        pytest.fail(f"Joined coverage opened existing file contents at bind time: {path}")

    row = production_joined_row(parent, brief)
    with monkeypatch.context() as guard:
        guard.setattr(Path, "read_bytes", unexpected_read)
        _bind_partial_done_coverage(runtime, worker, parent, fileset, row)
    assert authority == {"editable_paths": list(declared)}
    return runtime


@pytest.mark.parametrize("second", [
    "fix paint_card to return 2",
    "change paint_card to strip trailing spaces",
    "modify the function paint_card to preserve input order",
    "fix function `paint_card` to accept empty labels",
])
def test_separate_symbol_keeps_the_original_file_span_and_one_time_notice(tmp_path, monkeypatch, second):
    brief = f"{FIRST} and {second}."
    runtime = _bind(tmp_path, monkeypatch, brief)
    coverage = runtime._partial_done_coverage.contract
    operation, = coverage.changes
    assert operation.path == FIRST_PATH
    assert brief.encode()[operation.span.start_byte:operation.span.end_byte] == FIRST.encode()
    assert coverage.behavior_clauses == compile_contract(brief, known_paths=tuple(SOURCES)).behavior_clauses
    kwargs = {"product_paths": tuple(SOURCES), "check_paths": ("tests/test_card.py",), "runner_kind": "pytest"}
    assert not applicable(brief, **kwargs)
    assert applicable(brief + " Reject empty images.", **kwargs)

    first = request_submission(runtime, source="model", settled_mutations=())
    assert first.notice and not first.accepted
    assert [op.path for op in first.coverage.outstanding] == [FIRST_PATH]
    retry = request_submission(runtime, source="model", settled_mutations=())
    assert retry.accepted and not retry.notice
    assert retry.coverage.candidate_digest == first.coverage.candidate_digest


@pytest.mark.parametrize("subject", ["paint_card", "`paint_card`"])
@pytest.mark.parametrize("suffix", [
    "should printing resume",
    "in case printing resumes",
    "in the event printing resumes",
    "once printing resumes",
    "maybe",
    "otherwise",
    "conditionally",
    "if printing resumes",
])
def test_suffixes_that_can_qualify_the_file_command_do_not_impose_a_notice(tmp_path, monkeypatch, subject, suffix):
    brief = f"{FIRST} and fix {subject} to return 2 {suffix}."
    runtime = _bind(tmp_path, monkeypatch, brief)
    assert not runtime._partial_done_coverage.contract.changes
    first = request_submission(runtime, source="model", settled_mutations=())
    assert first.accepted and not first.notice


@pytest.mark.parametrize(("extra", "omitted"), [
    (SOURCES[OWNER_PATH], ()),
    (SOURCES[OWNER_PATH], (OTHER_PATH,)),
    ("SIDE = 1\n", (OTHER_PATH,)),
    ("def pａint_card(): return 1\n", ()),
    ("class Cards:\n    def paint_card(self): return 1\n", ()),
])
def test_duplicate_or_unobserved_public_owners_withhold_recovery(tmp_path, monkeypatch, extra, omitted):
    brief = f"{FIRST} and fix paint_card to return 2."
    runtime = _bind(tmp_path, monkeypatch, brief, sources={**SOURCES, OTHER_PATH: extra}, omitted=omitted)
    assert not runtime._partial_done_coverage.contract.changes
    first = request_submission(runtime, source="model", settled_mutations=())
    assert first.accepted and not first.notice


@pytest.mark.parametrize(("subject", "expect_notice"), [
    ("paint_card", False),
    ("the function `paint_card`", False),
    ("`paint_card`", True),
])
def test_a_method_is_only_eligible_under_the_existing_quoted_form(tmp_path, monkeypatch, subject, expect_notice):
    brief = f"{FIRST} and fix {subject} to return 2."
    method = "class Cards:\n    def paint_card(self): return 1\n"
    runtime = _bind(tmp_path, monkeypatch, brief, sources={**SOURCES, OWNER_PATH: method})
    first = request_submission(runtime, source="model", settled_mutations=())
    assert first.notice is expect_notice
    assert first.accepted is not expect_notice


def test_repeated_behavior_source_does_not_change_occurrences_or_enrollment(tmp_path, monkeypatch):
    joined = f"{FIRST} and fix paint_card to return 2."
    brief = f"{joined} {joined}"
    runtime = _bind(tmp_path, monkeypatch, brief)
    coverage = runtime._partial_done_coverage.contract
    assert not coverage.changes
    assert coverage.behavior_clauses == compile_contract(brief, known_paths=tuple(SOURCES)).behavior_clauses
    assert not applicable(brief, product_paths=tuple(SOURCES), check_paths=("tests/test_card.py",), runner_kind="pytest")
    assert request_submission(runtime, source="model", settled_mutations=()).accepted
