"""A generated check that expects an exception fails when none is raised, and does not refuse done.

pytest reports that with the same exception type as ``pytest.fail()``, so it used to count as a
check that could not be measured.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import kernel_blind_witness as witness
import kernel_witness_execution as execution
import pytest

NODE = "tests/_witness/test_W_O1.py::test_O1_behavior"
HEAD = "import pytest\nfrom rules import publish\n\ndef test_O1_behavior():\n"
SILENT = "def publish(edits):\n    return len(edits)\n"
RAISES = "def publish(edits):\n    if not edits:\n        raise ValueError('no edits')\n    return len(edits)\n"


def _unsandboxed(command: list[str], workspace: Path, *, timeout: float, **_sandbox_options: object):
    completed = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=timeout)
    return SimpleNamespace(timed_out=False, completed=completed)


@pytest.fixture(autouse=True)
def _no_sandbox(monkeypatch):
    """The classification under test does not depend on the sandbox around the check."""
    monkeypatch.setattr(witness, "_run_witness_sandboxed", _unsandboxed)
    monkeypatch.setattr(witness, "_witness_test_python", lambda: sys.executable)


def _observe(root: Path, body: str, product: str = SILENT) -> tuple[str, str, bool]:
    """Run one check node as the engine does."""
    (root / "tests/_witness").mkdir(parents=True, exist_ok=True)
    (root / "rules.py").write_text(product, encoding="utf-8")
    (root / NODE.partition("::")[0]).write_text(HEAD + body, encoding="utf-8")
    not_raised: set[str] = set()
    _, outcome, observation = execution._execute_selector(
        root, NODE, "O1", execution._tree_revision(root), None, 120, not_raised=not_raised)
    return outcome, observation, NODE in not_raised


@pytest.mark.parametrize(("body", "line", "expected"), [
    ("    with pytest.raises(ValueError):\n        publish([])\n", 5, "<class 'ValueError'>"),
    ("    pytest.raises(ValueError, publish, [])\n", 5, "<class 'ValueError'>"),
    ("    publish([])\n    with pytest.raises((ValueError, KeyError)):\n        publish([])\n", 6,
     "any of (<class 'ValueError'>, <class 'KeyError'>)"),
])
def test_a_missing_exception_is_a_failure_with_its_line(tmp_path, body, line, expected):
    outcome, observation, not_raised = _observe(tmp_path, body)
    assert (outcome, not_raised) == ("product_red", True)
    assert observation == f"Failed: DID NOT RAISE {expected} [tests/_witness/test_W_O1.py:{line}]"


@pytest.mark.skipif(not hasattr(pytest, "RaisesGroup"), reason="this pytest has no RaisesGroup")
def test_a_missing_exception_group_is_a_failure(tmp_path):
    outcome, observation, not_raised = _observe(
        tmp_path, "    with pytest.RaisesGroup(ValueError):\n        publish([])\n")
    assert (outcome, not_raised) == ("product_red", True)
    assert "DID NOT RAISE" in observation


def test_the_repaired_product_passes(tmp_path):
    body = "    with pytest.raises(ValueError):\n        publish([])\n"
    assert _observe(tmp_path, body, RAISES) == ("pass", "passed", False)


@pytest.mark.parametrize("body", [
    "    pytest.fail('DID NOT RAISE <class ValueError>')\n",
    "    pytest.fail('cannot set up')\n",
    "    with pytest.raises(ValueError):\n        pytest.fail('DID NOT RAISE')\n",
    "    with pytest.raises(ValueError):\n        missing_name()\n",
    "    with pytest.raises(ValueError):\n        pytest.skip('later')\n",
])
def test_other_failures_of_the_check_keep_their_verdict(tmp_path, body):
    outcome, _, not_raised = _observe(tmp_path, body)
    assert (outcome, not_raised) == ("setup_error", False)


@pytest.mark.parametrize("body", [
    "    with pytest.raises(ValueError, match='other'):\n        publish([])\n",
    "    with pytest.raises(KeyError):\n        publish([])\n",
])
def test_a_wrong_exception_stays_an_ordinary_failure(tmp_path, body):
    outcome, _, not_raised = _observe(tmp_path, body, RAISES)
    assert (outcome, not_raised) == ("product_red", False)


def _verdict(outcome: str, *, not_raised: bool = False, node: str = NODE) -> execution.WitnessVerdict:
    return execution._verdict("O1", node, "sha256:x", outcome, "seen", not_raised=not_raised)


@pytest.mark.parametrize(("rows", "status"), [
    ([_verdict("product_red", not_raised=True)], "reported"),
    ([_verdict("product_red", not_raised=True), _verdict("pass", node=NODE + "_b")], "reported"),
    ([_verdict("product_red", not_raised=True), _verdict("product_red", node=NODE + "_b")], "red"),
    ([_verdict("product_red")], "red"),
])
def test_only_an_ordinary_failure_refuses_done(rows, status):
    assert witness._executed_witness_statuses(rows)["O1"][0] == status


def test_the_receipt_of_an_ordinary_failure_is_unchanged():
    assert "not_raised" not in execution._receipt_fields(_verdict("product_red"))
    assert execution._receipt_fields(_verdict("product_red", not_raised=True))["not_raised"] is True


def test_an_async_check_with_a_missing_exception_carries_both_facts(tmp_path):
    """The child reports one set of facts. With two of them the host would lose the check."""
    (tmp_path / "tests/_witness").mkdir(parents=True)
    (tmp_path / "rules.py").write_text("async def publish(edits):\n    return len(edits)\n", encoding="utf-8")
    (tmp_path / NODE.partition("::")[0]).write_text(
        "import pytest\nfrom rules import publish\n\nasync def test_O1_behavior():\n"
        "    with pytest.raises(ValueError):\n        await publish([])\n", encoding="utf-8")
    not_raised: set[str] = set()
    coroutines: set[str] = set()
    _, outcome, observation = execution._execute_selector(
        tmp_path, NODE, "O1", execution._tree_revision(tmp_path), None, 120, not_raised=not_raised, coroutines=coroutines)
    assert (outcome, not_raised, coroutines) == ("product_red", {NODE}, {NODE}), observation
    assert "DID NOT RAISE <class 'ValueError'> [tests/_witness/test_W_O1.py:5]" in observation
