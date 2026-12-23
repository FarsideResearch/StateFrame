"""Verify public expectation grounding at the TESTMAKER admission boundary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
from kernel_testmaker_domain import FailureSite
from kernel_testmaker_exec import execute
from tools.pinned_tree import pinned_tree

_SWITCH = "STATEFRAME_TESTMAKER_GROUNDING"
_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.host_sandbox
def test_uses_only_the_assertions_that_failed(tmp_path):
    from kernel_testmaker_grounding import Grounding

    (tmp_path / "subject.py").write_text(
        "def observe(value):\n    return value\n", encoding="utf-8"
    )
    source = dedent("""\
        from subject import observe

        def test_different_input():
            assert observe("_Sample") == "SAMPLE"

        def test_from_clause():
            assert observe(0) == "stable   result"

        def test_from_visible():
            assert "expected value" == observe(4)

        def test_from_issue():
            assert observe(0) == 1_000

        def test_computed():
            basis = "prefix"
            expected = len(basis) + 2
            assert observe(0) == expected

        def test_sorted():
            assert observe(0) == sorted(["prefix", "stable result"])

        def test_mutation():
            expected = ["prefix"]
            alias = expected
            ignored = alias.append("unpublished")
            assert observe(0) == expected

        def test_unsupported_leaf():
            expected = sorted(["prefix", "unpublished"])
            assert observe(0) == expected

        def test_boolean():
            assert observe(0) is True

        def test_passed_assertion():
            assert observe("private setup") == "private setup"
            assert observe(0) == "stable result"
    """)
    clause = "1. Return 'stable result' using the 'prefix' and 2."
    issue = f"The output may also be 1,000 or 1.00e3.\n{clause}"
    visible = dedent("""\
        === tests/test_subject.py ===
        from subject import observe as public_observe
        EXPECTED = 'expected value'

        def test_example():
            assert public_observe('Sample') == 'SAMPLE'
            assert public_observe(True) is True
    """)
    result = execute(tmp_path, "test_grounding.py", source, python=sys.executable)
    grounding = Grounding(tmp_path, clause, issue, visible)
    assert result.verdict == "RED"
    assert all(
        test.verdict == "RED" and test.assertion_failures for test in result.tests
    )
    assert {
        test.name: grounding.accepts(source, test.name, test.assertion_failures)
        for test in result.tests
    } == {
        "test_different_input": False,
        "test_from_clause": True,
        "test_from_visible": True,
        "test_from_issue": True,
        "test_computed": True,
        "test_sorted": True,
        "test_mutation": False,
        "test_unsupported_leaf": False,
        "test_boolean": False,
        "test_passed_assertion": True,
    }


@pytest.mark.parametrize(
    ("expected", "clause", "accept"),
    [
        ("True", "Return true.", True),
        ("False", "Return true.", False),
        ("None", "Return null.", True),
        ("None", "Raise an error.", False),
        ("None", "Return false.", False),
    ],
)
def test_boolean_and_null_evidence_is_specific_to_the_clause(
    tmp_path, expected, clause, accept
):
    from kernel_testmaker_grounding import Grounding

    (tmp_path / "subject.py").write_text(
        "def get_value():\n    return 1\n", encoding="utf-8"
    )
    source = f"from subject import get_value\ndef test_value():\n    assert get_value() is {expected}\n"
    public = Grounding(tmp_path, clause, f"True, False and None.\n{clause}", "")
    assert (
        public.accepts(
            source, "test_value", ((FailureSite(False, 3, 4), "AssertionError", False),)
        )
        is accept
    )


def test_every_observed_failure_site_must_be_grounded(tmp_path):
    from kernel_testmaker_grounding import Grounding

    source = "def test_value():\n    assert 8 == 9\n    assert 8 == 10\n"
    grounding = Grounding(tmp_path, "8 and 9", "8 and 9", "")
    first = (FailureSite(False, 2, 4), "AssertionError", False)
    second = (FailureSite(False, 3, 4), "AssertionError", False)
    assert grounding.accepts(source, "test_value", (first,))
    assert not grounding.accepts(source, "test_value", (first, second))


@pytest.mark.host_sandbox
def test_checks_an_exception_expectation_without_mistaking_a_product_exception_for_an_assertion(
    tmp_path,
):
    from kernel_testmaker_grounding import Grounding

    (tmp_path / "subject.py").write_text(
        "def observe():\n    return 1\n\ndef broken():\n    raise AssertionError('internal invariant')\n",
        encoding="utf-8",
    )
    source = dedent("""\
        import pytest as checks
        from subject import broken, observe

        def test_missing_exception():
            with checks.raises(ValueError):
                observe()

        def test_internal_exception():
            assert broken() == "unpublished"
    """)
    result = execute(tmp_path, "test_grounding.py", source, python=sys.executable)
    failures = {test.name: test.assertion_failures for test in result.tests}
    assert all(failures.values())
    for clause, accepts in [
        ("Handle invalid values.", False),
        ("Raise ValueError.", True),
    ]:
        grounding = Grounding(tmp_path, clause, clause, "")
        assert grounding.accepts(
            source, "test_internal_exception", failures["test_internal_exception"]
        )
        assert (
            grounding.accepts(
                source, "test_missing_exception", failures["test_missing_exception"]
            )
            is accepts
        )


def _capture(workspace: Path, ready: Path) -> dict:
    # Freeze the producer at the solver boundary on both source trees.
    from kernel_first_green_disclosure import carry_witness_reds
    from kernel_testmaker import _Run, drain
    from kernel_testmaker_worker import Worker
    from kernel_witness_execution import execute_current

    issue = "Keep the formatting contract.\n\n1. `subject.format_value` returns an uppercase value.\n"
    requests = []
    journal = []

    def provider(body):
        requests.append(json.dumps(body, ensure_ascii=False).encode().hex())
        schema = body["response_format"]["json_schema"]["name"]
        if schema == "obligations":
            return json.dumps(
                {
                    "obligations": [
                        {
                            "behavior": "Format a value",
                            "entry": "format_value",
                            "inputs": "a string",
                            "expected": "uppercase",
                        }
                    ]
                }
            )
        if schema == "consistency":
            return '{"contradicts":[]}'
        assert schema == "test"
        return json.dumps(
            {
                "filename": "test_tm_generated.py",
                "code": "from subject import format_value\n\n"
                "def test_o1_value():\n    assert format_value('_Key') == 'KEY'\n",
            }
        )

    state = SimpleNamespace(
        journal=SimpleNamespace(
            emit=lambda kind, **fields: journal.append({"kind": kind, **fields})
        ),
        owner=SimpleNamespace(_receipts=[], current_step=1),
        messages=[],
        snapshot_id="snapshot",
    )
    worker = Worker()
    worker._run(
        workspace, issue, None, frozenset(), provider, "green", sys.executable, 4000
    )
    drain(state, run=_Run("green", issue, worker), ready_path=ready)
    if rail := getattr(state, "_blind_witness_state", None):
        execute_current(workspace, rail, state.journal)
    envelope = {"messages": []}
    carry_witness_reds(state, envelope["messages"], call_purpose="ORDINARY")
    return {
        "requests": [
            *requests,
            json.dumps(envelope, ensure_ascii=False).encode().hex(),
        ],
        "journal": b"".join(json.dumps(row).encode() + b"\n" for row in journal).hex(),
        "ready": ready.read_bytes().hex(),
        "kinds": [row["kind"] for row in journal],
    }


def _sample(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "subject.py").write_text(
        "def format_value(value):\n    return value.strip().upper()\n", encoding="utf-8"
    )
    test = "from subject import format_value\n\ndef test_public():\n    assert format_value('Key') == 'KEY'\n"
    (workspace / "tests/test_subject.py").write_text(test, encoding="utf-8")
    return workspace


def _without_report_fields(captured):
    """Drop what only the run summary reads; receipts now name the product files they ran on."""
    rows = [json.loads(line) for line in bytes.fromhex(captured["journal"]).splitlines()]
    for row in rows:
        if row["kind"] in {"witness_executed", "witness_execution_bounded"}:
            row.pop("product", None)
            row.pop("requirement", None)
    return {**captured, "journal": b"".join(json.dumps(row).encode() + b"\n" for row in rows).hex()}


@pytest.mark.host_sandbox
def test_off_has_identical_request_journal_and_ready_tape_bytes(
    tmp_path, tmp_path_factory
):
    workspace = _sample(tmp_path)
    baseline = pinned_tree("5c47125b", tmp_path_factory)

    def run(source, arm, switch=None):
        root = source / "src"
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(root), str(root / "stateframe/engine"))),
            "STATEFRAME_DECOMP_ATOMS": "on",
            "STATEFRAME_TESTMAKER": "on",
            "STATEFRAME_WITNESS_EXECUTION": "on",
        }
        env.pop(_SWITCH, None)
        if switch is not None:
            env[_SWITCH] = switch
        process = subprocess.run(
            [
                sys.executable,
                str(__file__),
                str(workspace),
                str(tmp_path / f"{arm}.json"),
            ],
            env=env,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    old = run(baseline, "baseline")
    off = run(_ROOT, "off", "off")
    assert "decomp_atom_routed" in old["kinds"]
    assert len(old["requests"]) > 1
    assert _without_report_fields(off) == _without_report_fields(old)

    on = run(_ROOT, "default")
    assert "decomp_atom_routed" not in on["kinds"]
    events = [json.loads(line) for line in bytes.fromhex(on["journal"]).splitlines()]
    assert [
        row["reason"] for row in events if row["kind"] == "testmaker_precision_refused"
    ] == [
        "ungrounded_expectation",
        "ungrounded_expectation",
    ]
    assert not any(row["kind"] == "witness_executed" for row in events)
    assert json.loads(bytes.fromhex(on["requests"][-1])) == {"messages": []}


if __name__ == "__main__":
    print(json.dumps(_capture(Path(sys.argv[1]), Path(sys.argv[2]))))
