"""Scripted public run for the opt-in host required-test ledger."""
from __future__ import annotations

import json

import pytest

from ._support import run_case


pytestmark = pytest.mark.host_sandbox


def _run_breaking_edit(tmp_path, **env_overrides):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("def value():\n    return 'good'\n", encoding="utf-8")
    (repo / "tests" / "test_value.py").write_text(
        "from app import value\n\n\ndef test_value_is_good():\n    assert value() == 'good'\n",
        encoding="utf-8",
    )
    script = tmp_path / "required-test-ledger.script.json"
    script.write_text(json.dumps({
        "model": "scripted",
        "tokenize": {"mode": "ok"},
        "steps": [
            {"tool": "read", "arguments": {"path": "app.py"}},
            {"tool": "str_replace", "arguments": {
                "path": "app.py",
                "old_str": "return 'good'",
                "new_str": "return 'bad'",
            }},
            {"tool": "run_tests", "arguments": {"target": "tests/test_value.py"}},
            {"tool": "done", "arguments": {"summary": "The requested edit is complete."}},
        ],
    }), encoding="utf-8")

    return run_case(
        tmp_path,
        str(script),
        repo=repo,
        default_test_cmd=False,
        flags=("--test-cmd", "python -m pytest -q tests/test_value.py", "--target", "app.py",
               "--max-turns", "4"),
        env_overrides={"STATEFRAME_REQUIRED_TEST_LEDGER": "on", **env_overrides},
        task="Change app.py and run its selected pytest check.",
    )


def test_scripted_run_reports_baseline_test_failure_once(tmp_path):
    # Deliver the failing capture so the host ledger can observe its regression.
    case = _run_breaking_edit(tmp_path, STATEFRAME_BEST_CHECKPOINT="off")

    assert case.summary is not None, case.process.stdout + case.process.stderr
    ledger = case.summary["required_test_ledger"]
    assert case.summary["tests_before"]["passed"] is True
    assert case.summary["tests_after"]["passed"] is False
    assert ledger["state"] == "regressed"
    assert ledger["missing"] == []
    assert ledger["failed"] == ["tests/test_value.py::test_value_is_good"]
    assert ledger["passed"] == []
    fire_count = int(ledger["state"] == "regressed")
    assert fire_count == 1


def test_scripted_run_ledger_reports_the_default_checkpoint(tmp_path):
    case = _run_breaking_edit(tmp_path)

    assert case.summary is not None, case.process.stdout + case.process.stderr
    checkpoint = json.loads((case.run_dir / "best-checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["chosen"] < checkpoint["last_capture"]
    assert checkpoint["candidates"][checkpoint["chosen"]]["tests_kept"] == 1
    assert any(candidate["index"] > 0 and candidate["tests_kept"] == 0
               for candidate in checkpoint["candidates"]), checkpoint
    assert case.diff == ""
    assert case.summary["tests_before"]["passed"] is True
    assert case.summary["tests_after"]["passed"] is True
    assert case.summary["required_test_ledger"] == {
        "state": "ok",
        "missing": [],
        "failed": [],
        "passed": ["tests/test_value.py::test_value_is_good"],
    }
