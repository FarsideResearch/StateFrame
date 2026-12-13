"""A failure reported to the developer should select that same example on retry."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import kernel_visible_refresh
import pytest
import task_runners
from kernel_reasoning_ledger import classify_receipt


@pytest.mark.parametrize("node", [
    "tests/test_total.py::test_tax",
    "tests/test_total.py::TestCart::test_tax[usd-ny]",
    "tests/test_total.py::TestCart::test_tax[gift card]",
    "tests/test_total.py::TestCart::test_tax[tax - NY]",
    "tests/test_total.py::TestCart::test_tax[[a] - [b]]",
    "tests/test_total.py::TestCart::test_tax[eu::fr/ca]",
    "legacy tests/test_tax-rate.py::test_cost[US]",
])
def test_summary_preserves_one_complete_node_in_failure_feedback(tmp_path: Path, node: str):
    output = f"\x1b[31mFAILED\x1b[0m {node} - assert [1] == [2] - price\n1 failed in 0.01s\n"
    result = task_runners.parse_pytest_output(output, "", 1)
    assert result.failed_nodes == (node,)
    assert result.primary_failure == node
    failure = kernel_visible_refresh.failure_from_output(output, repo_root=tmp_path)
    assert failure.test_id == node
    assert f"Visible test {node} failed." in failure.cue
    assert classify_receipt("run_tests", "{}", result.legacy_output)["detail"] == node


def test_summary_deduplicates_only_identical_rows_and_preserves_order():
    first = "tests/test_total.py::TestCart::test_cost[card-usd]"
    second = "tests/test_total.py::TestCart::test_cost[card-eur]"
    third = "tests/test_total.py::TestCart::test_cost[gift card]"
    output = (f"FAILED {first} - assert 1 == 2\nFAILED {second}\n"
              f"ERROR {third} - ValueError: missing fee\nERROR {first}\n"
              "2 failed, 2 errors in 0.02s\n")
    result = task_runners.parse_pytest_output(output, "", 1)
    assert result.failed_nodes == (first, second, third)
    assert result.primary_failure == first


@pytest.mark.parametrize(("diagnostic", "fallback"), [
    ("something - tests/test_x.py::test_y", "something"),
    ("test.txt::example - tests/test_x.py::test_y", "test.txt::example"),
    ("test_x.py::test_y[unfinished id\nmore]", "test_x.py::test_y[unfinished"),
])
def test_diagnostic_text_is_not_part_of_the_node(tmp_path: Path, diagnostic: str, fallback: str):
    output = f"FAILED {diagnostic}\n1 failed in 0.01s\n"
    result = task_runners.parse_pytest_output(output, "", 1)
    assert result.failed_nodes == (fallback,)
    failure = kernel_visible_refresh.failure_from_output(output, repo_root=tmp_path)
    assert failure.test_id == fallback
    assert classify_receipt("run_tests", "{}", result.legacy_output)["detail"] == fallback


def test_failure_ids_can_be_reused_as_exact_pytest_selectors(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    path = tmp_path / "test_cart.py"
    path.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('value', [1, 2, 3], ids=['ok', 'gift card-usd', 'gift card-eur'])\n"
        "class TestCart:\n"
        "    def test_cost(self, value):\n"
        "        assert value == 1\n",
        encoding="utf-8",
    )
    node = "test_cart.py::TestCart::test_cost[gift card-eur]"
    direct = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "--", node],
        cwd=tmp_path, text=True, capture_output=True, timeout=30, check=False,
    )
    assert direct.returncode == 1 and f"FAILED {node}" in direct.stdout
    failure = kernel_visible_refresh.failure_from_output(direct.stdout, repo_root=tmp_path)
    rerun = task_runners.run_pytest(tmp_path, "test_cost", explicit=failure.test_id, requires_db=False)
    assert rerun.selected == (node,)
    assert rerun.failed_nodes == (node,)
    assert rerun.collected == 1 and rerun.exit_code == 1
    assert "assert 3 == 1" in rerun.output_tail
