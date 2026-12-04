"""Tests for the JIT clause splice (stateframe.engine.kernel_jit_clauses).

Covers stem and class-name matching, issue clause resolution, eligibility gates, first-edit dedup, paragraph dedup
across modules, the byte budget, disk source confinement to root, env parsing and matching scale.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import kernel_jit_clauses as jc

ISSUE = (
    "# Task\n\n"
    "1. Load the settings file on boot.\n\n"
    "2. Reject empty tokens.\n\n"
    "3. The LedgerGate must refuse writes once the quota is spent.\n\n"
    "# Notes\n\nnothing else\n"
)


def _render(path: str, kept: list[str]) -> str:
    return "\n\n" + jc.HEADER.format(path=path) + "\n\n" + "\n\n".join(kept)


def _block(state: jc.JitState, root: Path, *, path: str = "src/authorized_api.py", note: str = "",
           new_source: str = "", tool: str = "edit", budget_bytes: int = 8000, issue: str = ISSUE) -> str:
    return state.block(
        tool=tool, path=path, new_source=new_source, root=root, note=note, issue=issue, budget_bytes=budget_bytes,
    )


def test_snake_case_stem_matches_spaced_and_camel_paragraphs() -> None:
    note = "The Authorized API handles keys.\n\nAuthorizedApi retries on timeout.\n\nUnrelated paragraph about billing."
    hits = jc.matched(note, ISSUE, "src/authorized_api.py", new_source="")
    assert hits == [
        "The Authorized API handles keys.",
        "AuthorizedApi retries on timeout.",
    ]


def test_class_name_in_new_content_matches_paragraph_naming_it() -> None:
    new_source = "class ReportBuilder:\n    def render(self):\n        return ''\n"
    note = "ReportBuilder owns the export path.\n\nBillingCycle is covered elsewhere."
    hits = jc.matched(note, ISSUE, "src/exports.py", new_source=new_source)
    assert hits == ["ReportBuilder owns the export path."]


def test_short_names_are_ignored() -> None:
    # Names need 5+ chars, so 'Node' (4) and 'run' do not pull in unrelated paragraphs.
    new_source = "class Node:\n    pass\n\ndef run():\n    pass\n"
    note = "The Node graph is cached.\n\nrun things nightly."
    assert jc.matched(note, ISSUE, "src/other.py", new_source=new_source) == []


def test_clause_paragraph_matches_through_issue_clause_text() -> None:
    # 'Clause 3' never names the module; the issue text for clause 3 names LedgerGate, defined in the edited file.
    new_source = "class LedgerGate:\n    pass\n"
    note = "Clause 3: keep the invariant tight.\n\nClause 2: tokens must be non-empty."
    hits = jc.matched(note, ISSUE, "src/ledger_policy.py", new_source=new_source)
    assert hits == ["Clause 3: keep the invariant tight."]


def test_clause_paragraph_without_defined_name_does_not_match() -> None:
    # Stem is ledger_policy so only the clause-3 text (LedgerGate) could link the paragraph to the module.
    note = "Clause 3: keep the invariant tight."
    assert jc.matched(note, ISSUE, "src/ledger_policy.py", new_source="def helper_fn():\n    pass\n") == []


def test_ineligible_paths_and_tools_return_empty(tmp_path: Path) -> None:
    note = "Everything matches this paragraph about authorized api and tests."
    cases = [
        ("edit", "tests/x.py"),
        ("edit", "tests/_witness/test_a.py"),
        ("edit", "pkg/__init__.py"),
        ("edit", "docs/authorized_api.md"),
        ("read", "src/authorized_api.py"),
    ]
    for tool, path in cases:
        state = jc.JitState()
        assert _block(state, tmp_path, path=path, note=note, tool=tool) == "", (tool, path)
        assert not jc.eligible(tool, path)


def test_eligible_accepts_product_modules_and_edit_tools() -> None:
    for tool in ("edit", "str_replace", "file_create"):
        assert jc.eligible(tool, "src/stateframe/engine/kernel_x.py")
    assert jc.eligible("edit", "./pkg/mod.py")
    assert not jc.eligible("edit", "pkg/testsuite_helper.txt")
    assert not jc.eligible("edit", "")


def test_empty_note_does_not_consume_the_first_edit(tmp_path: Path) -> None:
    state = jc.JitState()
    note = "Paragraph about the authorized api."
    assert _block(state, tmp_path, note="") == ""
    assert _block(state, tmp_path, note=note) != ""


def test_fires_once_per_path_even_when_first_call_matched_nothing(tmp_path: Path) -> None:
    state = jc.JitState()
    note = "Paragraph about the authorized api."
    assert _block(state, tmp_path, note=note, new_source="", path="src/billing.py") == ""
    # Same path again, now the stem would match, but the first eligible edit already passed.
    assert _block(state, tmp_path, note=note, path="src/billing.py") == ""
    # A different path still gets its own first edit.
    assert _block(state, tmp_path, note=note, path="src/authorized_api.py") != ""


def test_paragraph_already_sent_for_module_a_not_resent_for_module_b(tmp_path: Path) -> None:
    state = jc.JitState()
    note = "AuthorizedApi retries on timeout.\n\nOther paragraph about the queue."
    first = _block(state, tmp_path, path="src/authorized_api.py", note=note)
    assert "AuthorizedApi retries on timeout." in first
    second = _block(state, tmp_path, path="src/api_client.py", note=note, new_source="class AuthorizedApi:\n    pass\n")
    assert second == ""


def test_budget_keeps_leading_whole_paragraphs(tmp_path: Path) -> None:
    p1 = "Authorized API paragraph one."
    p2 = "Authorized API paragraph two."
    p3 = "Authorized API paragraph three."
    note = "\n\n".join([p1, p2, p3])
    path = "src/authorized_api.py"
    exact_two = len(_render(path, [p1, p2]).encode("utf-8"))

    out = _block(jc.JitState(), tmp_path, note=note, budget_bytes=exact_two)
    assert out == _render(path, [p1, p2])

    out_small = _block(jc.JitState(), tmp_path, note=note, budget_bytes=exact_two - 1)
    assert out_small == _render(path, [p1])
    assert p3 not in out_small and p2 not in out_small


def test_budget_below_smallest_render_returns_empty(tmp_path: Path) -> None:
    p1 = "Authorized API paragraph one."
    smallest = len(_render("src/authorized_api.py", [p1]).encode("utf-8"))
    assert _block(jc.JitState(), tmp_path, note=p1, budget_bytes=smallest - 1) == ""
    assert _block(jc.JitState(), tmp_path, note=p1, budget_bytes=smallest) == _render("src/authorized_api.py", [p1])


def test_budget_counts_utf8_bytes_not_characters(tmp_path: Path) -> None:
    p1 = "Authorized API café — notes."  # multi-byte characters
    smallest_bytes = len(_render("src/authorized_api.py", [p1]).encode("utf-8"))
    assert len(_render("src/authorized_api.py", [p1])) < smallest_bytes
    assert _block(jc.JitState(), tmp_path, note=p1, budget_bytes=smallest_bytes - 1) == ""


def test_disk_source_is_read_from_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "src").mkdir(parents=True)
    (root / "src" / "quota.py").write_text("class OnDiskVault:\n    pass\n", encoding="utf-8")
    note = "OnDiskVault must be locked on write.\n\nNothing else here."
    hits = jc.matched(note, ISSUE, "src/quota.py", new_source="", disk_source=jc._disk_source(root, "src/quota.py"))
    assert hits == ["OnDiskVault must be locked on write."]

    out = _block(jc.JitState(), root, path="src/quota.py", note=note, new_source="")
    assert "OnDiskVault must be locked on write." in out


def test_path_escaping_root_is_ignored_safely(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "zeta_gate.py").write_text("class SecretVault:\n    pass\n", encoding="utf-8")
    note = "SecretVault stores the keys.\n\nGeneral paragraph about zeta gate."

    assert jc._disk_source(root, "../outside/zeta_gate.py") == ""
    # Outside file is not read, so its class never matches; only the stem (zeta gate) can.
    out = _block(jc.JitState(), root, path="../outside/zeta_gate.py", note=note, new_source="")
    assert "SecretVault" not in out
    assert out == _render("../outside/zeta_gate.py", ["General paragraph about zeta gate."])


def test_disk_source_handles_missing_and_directory_targets(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    assert jc._disk_source(tmp_path, "pkg/missing.py") == ""
    assert jc._disk_source(tmp_path, "pkg") == ""
    assert jc._disk_source(tmp_path, "") == ""


def test_enabled_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STATEFRAME_JIT_CLAUSES", raising=False)
    assert jc.enabled() is False
    assert jc.enabled({}) is False
    for raw in ("on", "1", "true", "TRUE", " On "):
        assert jc.enabled({"STATEFRAME_JIT_CLAUSES": raw}) is True, raw
    for raw in ("off", "0", "false", "", "yes"):
        assert jc.enabled({"STATEFRAME_JIT_CLAUSES": raw}) is False, raw
    monkeypatch.setenv("STATEFRAME_JIT_CLAUSES", "on")
    assert jc.enabled() is True


def test_budget_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STATEFRAME_JIT_CLAUSES_BYTES", raising=False)
    assert jc.budget() == jc.DEFAULT_BUDGET == 12000
    assert jc.budget({}) == 12000
    assert jc.budget({"STATEFRAME_JIT_CLAUSES_BYTES": "500"}) == 500
    assert jc.budget({"STATEFRAME_JIT_CLAUSES_BYTES": " 123 "}) == 123
    for raw in ("0", "-5", "abc", "1e3", ""):
        assert jc.budget({"STATEFRAME_JIT_CLAUSES_BYTES": raw}) == 12000, raw
    monkeypatch.setenv("STATEFRAME_JIT_CLAUSES_BYTES", "777")
    assert jc.budget() == 777


def test_paragraphs_split_on_blank_lines_and_drop_empties() -> None:
    # A whitespace-only line counts as a blank line, so "b" and "c" are separate paragraphs.
    assert jc.paragraphs("  a  \n\n\n  \n\nb\n   \nc\n\n") == ["a", "b", "c"]
    assert jc.paragraphs("single line") == ["single line"]
    assert jc.paragraphs(" \n\n ") == []


def test_clause_texts_extracts_numbered_clauses() -> None:
    clauses = jc.clause_texts(ISSUE)
    assert clauses["3"].startswith("The LedgerGate")
    assert "Reject empty tokens" in clauses["2"]


def test_scale_matching_is_linear(monkeypatch) -> None:
    """5000 paragraphs x 500 names: one compiled alternation and one search per paragraph.

    Operation counts, not wall time: the guard runs this under -n 16 on loaded hosts.
    """
    paragraphs = [f"Paragraph {i} discusses Clerk{i % 500:04d}Thing and the billing cycle." for i in range(5000)]
    note = "\n\n".join(paragraphs)
    issue = "".join(f"{i}. Clause text for item {i} naming Gizmo{i:04d}Part.\n\n" for i in range(1, 501))
    new_source = "".join(f"class Clerk{i:04d}Thing:\n    pass\n\n" for i in range(500))
    counts = {"compile": 0, "search": 0}
    real_compile = jc.re.compile

    class CountingPattern:
        def __init__(self, pattern):
            self._pattern = pattern

        def search(self, text):
            counts["search"] += 1
            return self._pattern.search(text)

    def counting_compile(pattern, flags=0):
        counts["compile"] += 1
        return CountingPattern(real_compile(pattern, flags))

    monkeypatch.setattr(jc.re, "compile", counting_compile)
    hits = jc.matched(note, issue, "src/ledger_flow.py", new_source=new_source)
    assert len(hits) == 5000
    assert counts == {"compile": 1, "search": 5000}


def test_timing_parsing():
    assert jc.timing({}) == "after"
    assert jc.timing({jc.TIMING_ENV: "BEFORE"}) == "before"
    assert jc.timing({jc.TIMING_ENV: "junk"}) == "after"


def test_hold_text_is_verbatim():
    assert jc.HOLD_TEXT == ("NOT APPLIED YET: nothing was written. Before you write this module, here is what your "
                            "design says it must do. Write it again with all of these covered.")
