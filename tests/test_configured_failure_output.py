from types import SimpleNamespace

import pytest
from kernel_visible_refresh import public_check_evidence

REQUIRED = "checks/test_contract.py"
OTHER = "checks/test_optional.py"


def check(scope, *, revision="rev", status="FAIL", outcome="BEHAVIOR_FAIL"):
    return {
        "selector_scope": list(scope),
        "revision": revision,
        "status": status,
        "outcome": outcome,
        "exit_code": int(status != "PASS"),
        "capture_complete": True,
        "reached_observation": True,
        "stdout": "example",
        "stderr": "",
    }


@pytest.fixture
def runtime(tmp_path):
    (tmp_path / "checks").mkdir()
    for path in (REQUIRED, OTHER):
        (tmp_path / path).write_text("def test_example(): pass\n")
    return SimpleNamespace(
        owner=SimpleNamespace(
            root=tmp_path,
            task_row={"public_tests": [OTHER], "protect_tests": "all"},
            f2p_ids=(REQUIRED,),
        ),
        product_revision="rev",
        _check_output_receipts={},
    )


def choose(runtime, *rows):
    runtime._check_output_receipts = dict(enumerate(rows))
    paths, chosen = public_check_evidence(runtime, prefer_required_failure=True)
    assert set(paths) == {REQUIRED, OTHER}
    assert public_check_evidence(runtime)[1] is rows[-1]
    return chosen


def test_later_optional_check_preserves_current_required_failure(runtime):
    primary, other = check([REQUIRED]), check([OTHER])
    assert choose(runtime, primary, other) is primary


@pytest.mark.parametrize(
    "earlier",
    [
        check([REQUIRED], revision="older"),
        check([REQUIRED], status="PASS", outcome="PASS"),
        check([REQUIRED, OTHER]),
        check([REQUIRED], outcome="ENVIRONMENT_ERROR"),
        {**check([REQUIRED]), "reached_observation": False},
    ],
)
def test_unconfirmed_or_superseded_results_never_gain_priority(runtime, earlier):
    latest = check([OTHER])
    assert choose(runtime, earlier, latest) is latest


def test_rerun_of_required_case_supersedes_earlier_failure(runtime):
    latest = check([OTHER])
    assert (
        choose(
            runtime,
            check([REQUIRED]),
            check([REQUIRED + "::test_a"], status="PASS", outcome="PASS"),
            latest,
        )
        is latest
    )


def test_distinct_required_selectors_keep_independent_results(runtime):
    runtime.owner.f2p_ids = (REQUIRED + "::test_a", REQUIRED + "::test_b")
    primary = check([REQUIRED + "::test_a"])
    assert (
        choose(
            runtime,
            primary,
            check([REQUIRED + "::test_b"], status="PASS", outcome="PASS"),
            check([OTHER]),
        )
        is primary
    )


@pytest.mark.parametrize(
    "recorded_harness, expected_primary",
    [("fixture-a", True), ("old", False), (None, False)],
)
def test_editable_tests_require_the_same_executed_harness(
    runtime, recorded_harness, expected_primary
):
    runtime.owner.task_row["protect_tests"] = "off"
    runtime.binding = lambda: {
        "product_revision": "rev",
        "test_harness_revision": "fixture-a",
    }
    runtime.test_receipts = [
        {
            "execution_ids": ["executed-primary"],
            "binding_stable": True,
            "after_binding": {"test_harness_revision": recorded_harness},
        }
    ]
    primary = {**check([REQUIRED]), "execution_id": "executed-primary"}
    other = check([OTHER])
    assert choose(runtime, primary, other) is (primary if expected_primary else other)
