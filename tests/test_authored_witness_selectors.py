"""Authored witness replay follows the check's selected public pytest targets."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import kernel_authored_witness as witness
import kernel_execution_policy as policy
import pytest
from kernel_live_projection import workspace_binding
from kernel_public_evidence import check_selectors
from kernel_row_role import (
    ABSENCE_ON_PARENT,
    NEW_BEHAVIOR,
    certification_blocked,
    observe,
    runtime_role,
)

COMMAND = (sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider")
BASE = "def subtotal(cents):\n    return cents\n"
FIRST = "test_prices.py"
SECOND = "test_delivery.py"
LOCAL = f"{FIRST}::TestPricing::test_total[local, west]"
TRACKED = f"{FIRST}::TestPricing::test_total[tracked, east]"
CLASS = f"{FIRST}::TestPricing"
OTHER_CLASS = f"{FIRST}::TestSubtotal"
SECOND_GREEN = f"{SECOND}::test_subtotal"
SECOND_RED = f"{SECOND}::test_delivery"

TEST_PRICES = """\
import prices
import pytest


class TestSubtotal:
    def test_amount(self):
        assert prices.subtotal(40) == 40


class TestPricing:
    @pytest.mark.parametrize(("tracked", "expected"), [
        pytest.param(False, 0, id="local, west"),
        pytest.param(True, 5, id="tracked, east"),
    ])
    def test_total(self, tracked, expected):
        result = prices.delivery_fee() if tracked else prices.subtotal(0)
        assert result == expected
"""
TEST_DELIVERY = """\
import prices


def test_subtotal():
    assert prices.subtotal(50) == 50


def test_delivery():
    assert prices.delivery_fee() == 5
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_AUTHORED_WITNESS", "on")
    monkeypatch.setenv("STATEFRAME_ROW_ROLE", "on")
    root = tmp_path / "project"
    root.mkdir()
    product = root / "prices.py"
    product.write_text(BASE, encoding="utf-8")
    runtime = SimpleNamespace(
        owner=SimpleNamespace(
            root=root, task_row={
                "id": "delivery", "public_baseline": "PASS",
                "public_entrypoints": ["prices.delivery_fee"],
                "files": {"prices.py": {"parent_src": BASE}},
            },
        ),
        _site_facts_entry={"status": "NOT_FOUND", "symbol": "delivery_fee"},
        binding=lambda: workspace_binding(root, "selector-test"),
    )
    observe(runtime)
    assert runtime_role(runtime)["role"] == NEW_BEHAVIOR
    (root / FIRST).write_text(TEST_PRICES, encoding="utf-8")
    (root / SECOND).write_text(TEST_DELIVERY, encoding="utf-8")
    return runtime


def _record(runtime, targets, *, exit_code=0, output="1 passed", command=COMMAND,
            execution_id="candidate-check"):
    return witness.note_test_run(
        runtime, selectors=check_selectors(runtime.owner.root, list(targets)),
        exit_code=exit_code, observation=output, command=command,
        binding={**runtime.binding(), "binding_stable": True, "host_execution_id": execution_id},
    )


@pytest.mark.parametrize(("targets", "receipt_file"), [
    pytest.param([LOCAL], None, id="green-param"),
    pytest.param([TRACKED], FIRST, id="red-on-parent-param"),
    pytest.param([OTHER_CLASS], None, id="green-class"),
    pytest.param([CLASS], FIRST, id="red-on-parent-class"),
    pytest.param([LOCAL, SECOND_GREEN], None, id="two-green-authored-files"),
    pytest.param([SECOND_RED, LOCAL], SECOND, id="only-second-file-certifies"),
])
def test_real_pytest_authored_selector(project, targets, receipt_file):
    root = project.owner.root
    (root / "prices.py").write_text(
        BASE + f"\ndef delivery_fee():\n    return {5 if receipt_file else 0}\n",
        encoding="utf-8",
    )
    result = policy.run_sandboxed((*COMMAND, "--", *targets), root, timeout=10)
    assert result.execution_stop is None
    check = result.completed
    output = f"{check.stdout}\n{check.stderr}"
    assert check.returncode == 0, output

    receipt = _record(project, targets, exit_code=check.returncode, output=output)

    assert certification_blocked(project) == (receipt_file is None)
    receipts = project._row_role_authored_receipts
    if receipt_file is None:
        assert receipt is None
        assert receipts == {}
    else:
        assert receipt is not None
        assert receipt["test_path"] == receipt_file
        assert receipt["witness_kind"] == ABSENCE_ON_PARENT
        assert receipt["check_identity"].startswith(receipt_file + "@sha256:")
        assert receipts == {receipt["receipt_id"]: receipt}


@pytest.mark.parametrize("separator", [
    pytest.param(("--",), id="separated-argv"),
    pytest.param((), id="legacy-argv"),
])
def test_replay_routes_ordered_cases_by_file(project, monkeypatch, separator):
    root = project.owner.root
    (root / "prices.py").write_text(BASE + "\ndef delivery_fee():\n    return 5\n", encoding="utf-8")
    calls = []
    targets = (TRACKED, SECOND_GREEN, str(root / FIRST), LOCAL, TRACKED)

    def run(argv, parent, **_settings):
        calls.append(tuple(argv))
        retained = SECOND if argv[-1] == SECOND_GREEN else FIRST
        assert (parent / retained).is_file()
        other = FIRST if retained == SECOND else SECOND
        assert not (parent / other).exists()
        assert (parent / "prices.py").read_text(encoding="utf-8") == BASE
        return SimpleNamespace(completed=subprocess.CompletedProcess(argv, 0, "1 passed", ""))

    monkeypatch.setattr(policy, "run_sandboxed", run)
    assert _record(project, targets, command=(*COMMAND, *separator, *targets)) is None
    assert calls == [
        (*COMMAND, "--", SECOND_GREEN),
        (*COMMAND, "--", TRACKED, FIRST, LOCAL, TRACKED),
    ]
    assert certification_blocked(project)


@pytest.mark.parametrize("directory", ["-checks", "@checks"], ids=["dash", "at-sign"])
def test_normalized_target_remains_positional(project, monkeypatch, directory):
    root = project.owner.root
    path = root / directory / FIRST
    path.parent.mkdir()
    path.write_text(TEST_PRICES, encoding="utf-8")
    target = f"{path}::TestPricing::test_total[local, west]"
    calls = []

    def run(argv, _parent, **_settings):
        calls.append(tuple(argv))
        return SimpleNamespace(completed=subprocess.CompletedProcess(argv, 0, "1 passed", ""))

    monkeypatch.setattr(policy, "run_sandboxed", run)
    assert _record(project, [target]) is None
    assert calls == [(*COMMAND, "--", f"./{directory}/{LOCAL}")]
    assert certification_blocked(project)


def test_selector_context_can_retire_and_rebind_same_receipt_id(project, monkeypatch):
    root = project.owner.root
    (root / "prices.py").write_text(BASE + "\ndef delivery_fee():\n    return 5\n", encoding="utf-8")
    calls = []

    def run(argv, _parent, **_settings):
        calls.append(argv[-1])
        code, output = (1, "1 failed: AssertionError") if argv[-1] == TRACKED else (0, "1 passed")
        return SimpleNamespace(completed=subprocess.CompletedProcess(argv, code, output, ""))

    monkeypatch.setattr(policy, "run_sandboxed", run)
    first = _record(project, [TRACKED])
    assert first is not None
    assert not certification_blocked(project)

    assert _record(project, [LOCAL], execution_id="other-case") is None
    assert certification_blocked(project)
    assert project._row_role_authored_receipts == {}

    rebound = _record(project, [TRACKED], execution_id="fresh-candidate-check")
    assert rebound is not None
    assert not certification_blocked(project)
    assert rebound["receipt_id"] == first["receipt_id"]
    assert rebound["test_path"] == FIRST
    assert rebound["host_execution_id"] == "fresh-candidate-check"
    assert calls == [TRACKED, LOCAL]


@pytest.mark.parametrize("switch", [
    pytest.param("STATEFRAME_AUTHORED_WITNESS", id="witness-off"),
    pytest.param("STATEFRAME_ROW_ROLE", id="row-role-off"),
])
def test_disabled_path_never_starts_parent(project, monkeypatch, switch):
    monkeypatch.setenv(switch, "off")

    def unexpected(*args, **kwargs):
        pytest.fail("disabled authored witness started a replay")

    monkeypatch.setattr(policy, "run_sandboxed", unexpected)
    assert _record(project, [TRACKED]) is None
    assert not hasattr(project, "_row_role_authored_receipts")
    assert certification_blocked(project) == (switch == "STATEFRAME_AUTHORED_WITNESS")
