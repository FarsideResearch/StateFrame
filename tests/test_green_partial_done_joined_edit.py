"""An explicit file operation can share a sentence with a separate behavior."""

import hashlib
from types import SimpleNamespace

import pytest
from joined_row_fixture import production_joined_row
from kernel_done_is_submit_authority import request_submission
from kernel_green_partial_done import compile_contract
from kernel_spec_obligations import applicable
from stateframe.engine.probes.react_repair import _bind_partial_done_coverage

FIRST = "lib/résumé.py"
SECOND = "lib/render.py"
OTHER = "lib/cache.py"
SOURCES = {
    FIRST: "def summary(): return ''\n",
    SECOND: "def render_rows(rows): return rows\n",
    OTHER: "SIZE = 10\n",
}
EDIT = f"Update `{FIRST}`"
BEHAVIOR = "update `render_rows` to preserve input order"
BRIEF = f"{EDIT} and {BEHAVIOR}."


def _bind(tmp_path, monkeypatch, brief, *, edits=(), sources=SOURCES, allowed=None, drop_capture_fields=False, **options):
    monkeypatch.setenv("STATEFRAME_GREEN_PARTIAL_DONE", "on")
    parent, worker = tmp_path / "parent", tmp_path / "worker"
    for root in (parent, worker):
        for path, source in sources.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            changed = root == worker and path in edits
            target.write_text(source + ("# edit\n" if changed else ""), encoding="utf-8")
    grant = {"editable_paths": list(sources if allowed is None else allowed)}
    runtime = SimpleNamespace(edit_contract={"edit_authority": grant})
    fileset = SimpleNamespace(parent=sources, public_tests={})
    row = production_joined_row(parent, brief, edit_paths=allowed)
    if drop_capture_fields:
        for key in ("tier", "scoped_edits", "allowed_product_paths"):
            row.pop(key)
    row.update(options)
    _bind_partial_done_coverage(runtime, worker, parent, fileset, row)
    assert grant == {"editable_paths": list(sources if allowed is None else allowed)}
    return runtime


@pytest.mark.parametrize("source", ["model", "host"])
@pytest.mark.parametrize("edits", [(), (OTHER,), (SECOND,), (FIRST,), (FIRST, SECOND)])
def test_joined_edit_warns_once_only_when_first_path_is_missed(tmp_path, monkeypatch, source, edits):
    runtime = _bind(tmp_path, monkeypatch, BRIEF, edits=edits)
    contract = runtime._partial_done_coverage.contract
    change, = contract.changes
    assert (change.operation, change.path) == ("modify", FIRST)
    assert contract.behavior_clauses == ((change.id, BRIEF[:-1]),)
    assert change.span.source_sha256 == hashlib.sha256(BRIEF.encode()).hexdigest()
    assert BRIEF.encode()[change.span.start_byte:change.span.end_byte] == EDIT.encode()
    first = request_submission(runtime, source=source, settled_mutations=())
    assert first.accepted is (FIRST in edits)
    assert first.notice is (bool(edits) and FIRST not in edits)
    if first.notice:
        assert f"modify {FIRST}" in first.refusal_detail
        assert SECOND not in first.refusal_detail
    retry = request_submission(runtime, source=source, settled_mutations=())
    assert retry.accepted is bool(edits)
    assert not retry.notice


def test_overlapping_file_and_behavior_do_not_start_spec_extraction(tmp_path, monkeypatch):
    brief = f"Modify   {FIRST}, and {BEHAVIOR}."
    contract = _bind(tmp_path, monkeypatch, brief)._partial_done_coverage.contract
    change, = contract.changes
    assert brief.encode()[change.span.start_byte:change.span.end_byte] == f"Modify   {FIRST}".encode()
    assert contract.behavior_clauses == compile_contract(brief, known_paths=tuple(SOURCES)).behavior_clauses
    options = {"product_paths": tuple(SOURCES), "check_paths": ("tests/test_render.py",), "runner_kind": "pytest"}
    assert not applicable(brief, **options)
    assert applicable(brief + " Reject blank labels.", **options)


@pytest.mark.parametrize("brief", [
    f"{EDIT} documentation and {BEHAVIOR}.", f"{EDIT} if needed and {BEHAVIOR}.",
    f"{EDIT} or {BEHAVIOR}.", f"Do not change files. {BRIEF}", f"Example: {BRIEF}",
    f"> {BRIEF}", f"```\n{BRIEF}\n```", f'"{BRIEF}"', f"{BRIEF[:-1]} if necessary.",
    BRIEF.replace("to preserve", "to not preserve"), BRIEF.replace("to preserve", "to describe"),
    f"{BRIEF[:-1]} with approval.", f"{BRIEF[:-1]} assuming permission.",
    f"{BRIEF[:-1]} except empty input.", f"{BRIEF[:-1]} in docs.",
    BRIEF.replace("preserve input order", "return the current behavior"),
    BRIEF.replace("preserve input order", "keep all repository files intact"),
    BRIEF.replace(FIRST, "missing.py"), BRIEF.replace(FIRST, "summary"),
    BRIEF.replace("render_rows", "unknown"), BRIEF.replace("render_rows", "summary"),
    f"{BEHAVIOR} and {EDIT}.", f"{EDIT} and create `render_rows` to store results at runtime.",
])
def test_uncertain_or_subordinate_edit_stays_unbound(tmp_path, monkeypatch, brief):
    runtime = _bind(tmp_path, monkeypatch, brief, edits=(OTHER,))
    assert not runtime._partial_done_coverage.contract.changes
    assert request_submission(runtime, source="model", settled_mutations=()).accepted


@pytest.mark.parametrize("options", [
    {"allowed": [SECOND, OTHER]}, {"allowed": [FIRST, OTHER]}, {"task_file_scope": [SECOND, OTHER]},
    {"protected_test_paths": [FIRST]},
    {"sources": {**SOURCES, OTHER: SOURCES[SECOND]}}, {"sources": {**SOURCES, SECOND: "# def render_rows(): pass"}},
    {"sources": {**SOURCES, SECOND: "def render_rows(:"}}, {"sources": {**SOURCES, "bin/render_rows": ""}},
])
def test_visible_files_and_ambiguous_names_are_not_grants(tmp_path, monkeypatch, options):
    runtime = _bind(tmp_path, monkeypatch, BRIEF, **options)
    assert not runtime._partial_done_coverage.contract.changes


def test_real_extensionless_second_file_keeps_file_priority(tmp_path, monkeypatch):
    runtime = _bind(tmp_path, monkeypatch, BRIEF, sources={**SOURCES, "render_rows": "text"})
    assert [c.path for c in runtime._partial_done_coverage.contract.changes] == [FIRST, "render_rows"]


def test_joined_file_without_capture_metadata_stays_unbound(tmp_path, monkeypatch):
    runtime = _bind(tmp_path, monkeypatch, BRIEF, edits=(OTHER,), drop_capture_fields=True)
    assert not runtime._partial_done_coverage.contract.changes
    receipt = request_submission(runtime, source="model", settled_mutations=())
    assert receipt.accepted and not receipt.notice


def test_joined_file_outside_actual_task_scope_stays_unbound(tmp_path, monkeypatch):
    runtime = _bind(tmp_path, monkeypatch, BRIEF, edits=(OTHER,), allowed=[SECOND, OTHER])
    assert not runtime._partial_done_coverage.contract.changes
    receipt = request_submission(runtime, source="model", settled_mutations=())
    assert receipt.accepted and not receipt.notice
