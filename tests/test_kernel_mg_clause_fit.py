"""Exercise both issue-driven edges against each numbered requirement in the corpus."""

import re
from pathlib import Path

import kernel_mg_invariant as invariant
import kernel_mg_runnable_probe as probe
import pytest

FIXTURES = Path(__file__).with_name("fixtures") / "mg"
SOURCE = "class Cache:\n    def commit_batch(self):\n        self.pending.clear()\n"


def _clauses(fixture, section):
    _, requirements = (FIXTURES / fixture).read_text(encoding="utf-8").split(f"## {section}\n")
    return re.findall(r"(?ms)^(\d+)\. (.*?)(?=^\d+\. |\n\n|\Z)", requirements)


def _issue_cases():
    for fixture, section, count in (
        ("permissions-issue.md", "Numbered requirements", 23),
        ("webhook-issue.md", "Requirements", 15),
    ):
        clauses = _clauses(fixture, section)
        assert [int(number) for number, _ in clauses] == list(range(1, count + 1))
        for number, clause in clauses:
            yield pytest.param(number, clause, id=f"{fixture}-{number}")


@pytest.mark.parametrize(("number", "clause"), _issue_cases())
def test_every_numbered_clause_fits_each_edge(tmp_path, number, clause):
    # Supply one common source match after the verbatim clause. Matching must
    # still use all the clause text, even when the rendered excerpt is shorter.
    issue = f"{number}. {clause}\n   On restart, Cache.commit_batch must always preserve pending."
    field_check = (
        "Interrupt Cache.commit_batch at that point, restart from the stored state, "
        "and assert that the stored fields the clause names match it."
    )
    for edge, expected in (
        (probe, field_check),
        (invariant, "Writes here: Cache.commit_batch: self.pending."),
    ):
        rendered = edge.render(tmp_path, "pkg/cache.py", SOURCE, issue)
        assert rendered is not None
        block, marker, _, _ = rendered
        assert block.startswith(f"{marker}\nIssue clause {number}: {clause[:24]}")
        assert block.endswith(expected)
        assert len(block.encode("utf-8")) <= edge.MAX_BLOCK_BYTES


@pytest.mark.parametrize(("number", "operation"), [
    ("4", "eligible"),
    ("6", "request"),
    ("7", "max_attempts"),
    ("8", "dead_letter"),
    ("9", "delivery"),
    ("10", "claim"),
    ("11", "worker_id"),
    ("12", "submission"),
    ("13", "outcome"),
    ("14", "lease_duration"),
])
def test_webhook_interruption_clauses_trigger_without_extra_issue_text(tmp_path, number, operation):
    clause = dict(_clauses("webhook-issue.md", "Requirements"))[number]
    rendered = probe.render(tmp_path, "webhook/worker.py", f"def {operation}(): pass", f"{number}. {clause}")
    assert rendered is not None
    block, marker, _, _ = rendered
    assert block.startswith(f"{marker}\nIssue clause {number}: ")
    assert block.endswith(
        f"Interrupt {operation} at that point, restart from the stored state, "
        "and assert that the stored fields the clause names match it."
    )
    assert len(block.encode("utf-8")) <= probe.MAX_BLOCK_BYTES
