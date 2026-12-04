"""Issue clauses: numbered-item parsing and the bounded clause table render."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))

import kernel_issue_clauses as ic  # noqa: E402


def _wrapped_items(count: int) -> str:
    lines = []
    for number in range(1, count + 1):
        lines.append(f"{number}. Requirement {number} says the widget must stay bounded under load")
        lines.append(f"   and the wrapped tail of item {number} continues here.")
        lines.append("")
    return "\n".join(lines)


def test_twenty_wrapped_items_under_requirements_join_and_number_in_order():
    text = "# Task\n\nIntro prose.\n\n## Requirements\n\n" + _wrapped_items(20)
    clauses = ic.issue_clauses(text)
    assert len(clauses) == 20
    assert [c.number for c in clauses] == [str(n) for n in range(1, 21)]
    assert {c.section for c in clauses} == {"Requirements"}
    assert clauses[0].text == (
        "Requirement 1 says the widget must stay bounded under load and the wrapped tail of item 1 continues here."
    )
    assert all("\n" not in c.text for c in clauses)


def test_lettered_and_dash_sub_items_join_into_parent():
    text = (
        "1. Support the three modes:\n"
        "   (a) read mode returns cached data\n"
        "   (b) write mode validates input\n"
        "   c) audit mode logs every call\n"
        "\n"
        "2. Keep the API stable.\n"
        "   - no renamed params\n"
    )
    clauses = ic.issue_clauses(text)
    assert [c.number for c in clauses] == ["1", "2"]
    assert clauses[0].text == (
        "Support the three modes: (a) read mode returns cached data (b) write mode validates input c) audit mode logs every call"
    )
    assert clauses[1].text == "Keep the API stable. - no renamed params"


def test_numbered_list_inside_fence_is_ignored():
    text = "1. First real item\n\n```python\n1. not an item\n2. also not\n```\n\n2. Second real item\n"
    clauses = ic.issue_clauses(text)
    assert [(c.number, c.text) for c in clauses] == [("1", "First real item"), ("2", "Second real item")]


def test_heading_inside_fence_does_not_change_section():
    text = "## Alpha\n1. one\n```\n## Fake\n```\n2. two\n"
    clauses = ic.issue_clauses(text)
    assert [c.section for c in clauses] == ["Alpha", "Alpha"]


def test_two_sections_keep_repeated_numbers_and_render_labels():
    text = "## Alpha\n1. a one\n2. a two\n3. a three\n## Beta\n1. b one\n2. b two\n3. b three\n"
    clauses = ic.issue_clauses(text)
    assert len(clauses) == 6
    assert [(c.section, c.number) for c in clauses] == [
        ("Alpha", "1"), ("Alpha", "2"), ("Alpha", "3"),
        ("Beta", "1"), ("Beta", "2"), ("Beta", "3"),
    ]
    out = ic.render_table(clauses)
    lines = out.splitlines()
    assert lines.count("[Alpha]") == 1
    assert lines.count("[Beta]") == 1
    assert lines.index("[Beta]") == 4
    assert lines[0] == "[Alpha]"


def test_paren_numbering_is_accepted():
    clauses = ic.issue_clauses("1) first thing\n2) second thing\n")
    assert [(c.number, c.text) for c in clauses] == [("1", "first thing"), ("2", "second thing")]


def test_issue_without_numbered_list_yields_nothing():
    text = "Just prose.\nNo numbers here.\n## Heading\nStill prose, 2024 was a year.\n"
    assert ic.issue_clauses(text) == []


def test_blank_line_then_unindented_prose_ends_item():
    clauses = ic.issue_clauses("1. Do the thing\n\nUnrelated prose line\n")
    assert [c.text for c in clauses] == ["Do the thing"]


def _big_issue(count: int = 60, body_chars: int = 500) -> list[ic.IssueClause]:
    body = ("alpha beta gamma delta " * 40)[:body_chars]
    text = "\n".join(f"{number}. Clause {number} {body}" for number in range(1, count + 1))
    return ic.issue_clauses(text)


def test_render_never_exceeds_budget_and_footer_counts_dropped_clauses():
    items = _big_issue()
    assert len(items) == 60
    out = ic.render_table(items, max_bytes=6000)
    assert len(out.encode("utf-8")) <= 6000
    match = re.search(r"\.\.\. \((\d+) more clauses; re-read the issue\)$", out)
    assert match is not None
    kept = [line for line in out.splitlines() if line.startswith("Clause ")]
    assert kept and kept[0].startswith("Clause 1:")
    assert len(kept) + int(match.group(1)) == 60


def test_small_issue_renders_every_clause_verbatim():
    items = [
        ic.IssueClause(number="1", text="Add a deadline.", section=""),
        ic.IssueClause(number="2", text="Reject zero values.", section=""),
        ic.IssueClause(number="3", text="Keep call shapes working.", section=""),
    ]
    assert ic.render_table(items) == (
        "Clause 1: Add a deadline.\nClause 2: Reject zero values.\nClause 3: Keep call shapes working."
    )


def test_overflow_falls_back_to_first_sentences_before_dropping():
    body = "Short first sentence. " + ("filler words " * 40)
    items = [ic.IssueClause(number=str(n), text=body, section="") for n in range(1, 21)]
    full_size = len(ic.render_table(items, max_bytes=10**9).encode("utf-8"))
    assert full_size > 6000
    out = ic.render_table(items, max_bytes=6000)
    assert len(out.encode("utf-8")) <= 6000
    assert "more clauses" not in out
    assert out.splitlines()[-1] == "Clause 20: Short first sentence."


def test_clause_longer_than_max_chars_is_truncated_with_ellipsis():
    long_text = "word " * 400
    out = ic.render_table([ic.IssueClause(number="1", text=long_text, section="")])
    assert out == "Clause 1: " + long_text.strip()[: ic.MAX_CLAUSE_CHARS - 3] + "..."


def test_custom_clause_cap_applies():
    out = ic.render_table(
        [ic.IssueClause(number="4", text="abcdefghijklmnop", section="")], max_clause_chars=10
    )
    assert out == "Clause 4: abcdefg..."


def test_tiny_budget_still_never_exceeds_limit():
    items = _big_issue(count=5, body_chars=120)
    out = ic.render_table(items, max_bytes=60)
    assert len(out.encode("utf-8")) <= 60
