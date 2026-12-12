"""Tests for design-note clause matching (stateframe.engine.kernel_design_clauses).

Covers stem and class-name matching, issue clause resolution, eligibility gates, paragraph splitting and matching scale.
"""

from __future__ import annotations

import kernel_design_clauses as jc

ISSUE = (
    "# Task\n\n"
    "1. Load the settings file on boot.\n\n"
    "2. Reject empty tokens.\n\n"
    "3. The LedgerGate must refuse writes once the quota is spent.\n\n"
    "# Notes\n\nnothing else\n"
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


def test_eligible_accepts_product_modules_and_edit_tools() -> None:
    for tool in ("edit", "str_replace", "file_create"):
        assert jc.eligible(tool, "src/stateframe/engine/kernel_x.py")
    assert jc.eligible("edit", "./pkg/mod.py")
    assert not jc.eligible("edit", "pkg/testsuite_helper.txt")
    assert not jc.eligible("edit", "")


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


