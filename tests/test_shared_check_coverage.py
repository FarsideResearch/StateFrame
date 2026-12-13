"""A check ID identifies an execution group. Coverage depends on the consumer."""

from itertools import permutations

import pytest
from kernel_authored_check import obligation_binding
from kernel_clause_discriminator import covered_requirement_ids


def requirement(name, **contract):
    return {"id": name, "check_refs": [{"id": "shared"}], "contract": contract}


def receipt(*reached, **fields):
    return {
        "check_id": "shared",
        "revision": "current",
        "status": "PASS",
        "execution": "EXECUTED",
        "assertion_reached": True,
        "reached_consumers": list(reached),
        **fields,
    }


def covered(rows, *receipts):
    return covered_requirement_ids(
        {"requirements": rows}, receipts, current_revision="current"
    )


A = requirement("a", consumers=["reader_a"])
B = requirement("b", source_unit_handles=["reader_b"])


@pytest.mark.parametrize("rows", list(permutations([A, B])))
@pytest.mark.parametrize(
    ("seen", "expected"),
    [
        ((), set()),
        (("reader_a",), {"a"}),
        (("reader_b",), {"b"}),
        (("reader_a", "reader_b"), {"a", "b"}),
    ],
)
def test_each_clause_keeps_its_own_consumer_scope(rows, seen, expected):
    assert covered(rows, receipt(*seen)) == expected


def test_each_receipt_must_cover_the_full_scope_for_which_it_counts():
    both = requirement("both", consumers=["reader_a", "reader_b"])
    rows = [A, B, both, requirement("universal", quantifier="all")]
    assert covered(rows, receipt("reader_a"), receipt("reader_b")) == {"a", "b"}
    assert covered(rows, receipt("reader_a", "reader_b")) == {"a", "b", "both"}
    assert covered(rows, receipt(coverage_complete=True)) == {"universal"}


def test_empty_declared_consumers_are_unknown_but_no_declaration_is_valid():
    rows = [requirement("unset"), requirement("empty", consumers=[])]
    for order in permutations(rows):
        assert covered(order, receipt(coverage_complete=True)) == {"unset"}


def test_a_stale_or_unexecuted_receipt_cannot_extend_coverage():
    assert covered(
        [A, B],
        receipt("reader_a"),
        receipt("reader_b", revision="old"),
        receipt("reader_b", execution="SKIPPED"),
    ) == {"a"}


def test_current_failure_still_protects_all_linked_requirements():
    assert not covered([A, B], receipt("reader_a", "reader_b"), receipt(status="FAIL"))


def test_authored_check_id_cannot_substitute_for_a_host_clause_binding():
    clause = "Reader A preserves settings."
    rows = [
        {**A, "exact_clause": clause},
        {**B, "exact_clause": "Reader B preserves settings."},
    ]
    authored = receipt(
        "reader_a",
        "reader_b",
        provenance={"kind": "AUTHORED_CHECK"},
        receipt_id="run-1",
        clause_id="a",
        check_hash="check",
        result="PASS",
        execution_identity="execution",
        run_identity="run",
        candidate_identity="candidate",
        candidate_digest="candidate digest",
        task_id="task",
        public_source_span={},
        environment_identity="env",
        parent_revision="previous",
        candidate_revision="current",
        certifies_clause=True,
        reached_observation=True,
        integrity=True,
        requirement_quote=clause,
    )
    assert not covered(rows, authored)
    bound = dict(
        authored,
        host_obligation_binding=obligation_binding(
            "a", clause, clause, source="ledger"
        ),
    )
    assert covered(rows, bound) == {"a"}
    assert not covered(rows, dict(bound, reached_consumers=["reader_b"]))
