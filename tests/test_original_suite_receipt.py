"""Unit tests for the original-suite receipt shown when a broad pytest run stops at collection."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest
from kernel_original_suite_receipt import (
    enabled,
    original_suite_receipt,
    should_trigger,
)

_HEADER_PREFIX = "Original suite rerun (tests/, host witnesses set aside, no -x):"


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _repo_with_collection_break(root: Path) -> Path:
    """Repo whose witness fails to import; two original tests fail and three pass."""
    _write(root / "mod.py", "VALUE = 1\n")
    _write(
        root / "tests" / "_witness" / "test_W_O1.py",
        """
        from mod import missing_name

        def test_witness():
            assert missing_name
        """,
    )
    _write(
        root / "tests" / "test_original.py",
        """
        def test_a_fail():
            assert False

        def test_b_fail():
            assert 1 == 2

        def test_c_pass():
            assert True

        def test_d_pass():
            assert True

        def test_e_pass():
            assert True
        """,
    )
    return root


def test_receipt_reports_original_failures_and_ignores_witnesses(tmp_path: Path) -> None:
    root = _repo_with_collection_break(tmp_path)
    receipt = original_suite_receipt(root, sys.executable)
    assert receipt is not None
    assert receipt.startswith(f"{_HEADER_PREFIX} 3 passed, 2 failed, 0 errors.")
    assert "FAILED tests/test_original.py::test_a_fail" in receipt
    assert "FAILED tests/test_original.py::test_b_fail" in receipt
    assert "_witness" not in receipt
    assert "fix them before relying on a green visible check" in receipt
    assert len(receipt) <= 1500


def test_all_passing_suite_yields_header_only(tmp_path: Path) -> None:
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    receipt = original_suite_receipt(tmp_path, sys.executable)
    assert receipt is not None
    assert receipt == f"{_HEADER_PREFIX} 1 passed, 0 failed, 0 errors."
    assert "0 failed" in receipt
    assert "\n" not in receipt


def test_timeout_reports_partial_not_a_pass(tmp_path: Path) -> None:
    _write(
        tmp_path / "tests" / "test_slow.py",
        "import time\n\ndef test_slow():\n    time.sleep(5)\n",
    )
    receipt = original_suite_receipt(tmp_path, sys.executable, timeout_s=1)
    assert receipt is not None
    assert "PARTIAL" in receipt
    assert "NOT a pass" in receipt
    assert "within 1s" in receipt


def test_missing_tests_directory_returns_none(tmp_path: Path) -> None:
    assert original_suite_receipt(tmp_path, sys.executable) is None
    assert original_suite_receipt(str(tmp_path), sys.executable) is None


def test_string_root_is_accepted(tmp_path: Path) -> None:
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    receipt = original_suite_receipt(str(tmp_path), sys.executable)
    assert receipt is not None
    assert "1 passed" in receipt


def test_missing_executable_returns_none(tmp_path: Path) -> None:
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    assert original_suite_receipt(tmp_path, str(tmp_path / "no-such-python")) is None


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("ERROR collecting tests/_witness/x.py\n1 error in 0.10s", 1, True),
        ("!!! stopping after 1 failures !!!\n1 failed in 0.02s", 1, True),
        ("Interrupted: 1 error during collection", 2, True),
        ("1 failed, 3 passed in 0.02s", 1, False),
        ("ERROR collecting tests/_witness/x.py", 0, False),
        ("1 failed, 3 passed in 0.02s", 0, False),
        ("", 1, False),
    ],
)
def test_should_trigger_table(stdout: str, returncode: int, expected: bool) -> None:
    assert should_trigger(stdout, returncode) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("on", True),
        ("ON", True),
        ("  on  ", True),
        ("off", False),
        ("", False),
        (None, False),
    ],
)
def test_enabled_reads_switch(monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool) -> None:
    if value is None:
        monkeypatch.delenv("STATEFRAME_IMPACTED_SUITE", raising=False)
    else:
        monkeypatch.setenv("STATEFRAME_IMPACTED_SUITE", value)
    assert enabled() is expected


def test_enabled_defaults_to_off_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STATEFRAME_IMPACTED_SUITE", raising=False)
    assert enabled() is False


def test_receipt_caps_listed_failures_and_length(tmp_path: Path) -> None:
    long_message = "x" * 400
    cases = "\n".join(
        f"def test_{index:02d}():\n    assert False, {long_message!r}\n" for index in range(20)
    )
    _write(tmp_path / "tests" / "test_many.py", cases)
    receipt = original_suite_receipt(tmp_path, sys.executable)
    assert receipt is not None
    assert len(receipt) <= 1500
    assert receipt.startswith(f"{_HEADER_PREFIX} 0 passed, 20 failed, 0 errors.")
    listed = [line for line in receipt.splitlines() if line.startswith(("FAILED ", "ERROR "))]
    assert len(listed) == 8
    assert all(len(line) <= 200 for line in listed)
    assert receipt.endswith("fix them before relying on a green visible check.")
