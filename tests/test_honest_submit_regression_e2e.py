"""The honest-submit regression gate runs through scripted provider turns."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from test_green_partial_done_continues_on_same_candidate import (
    DONE, _events, _run, step,
)


pytestmark = [
    pytest.mark.host_sandbox,
    pytest.mark.skipif(sys.platform != "linux", reason="uses Linux abstract Unix sockets"),
]


@pytest.fixture(autouse=True)
def _isolated_stateframe_home_for_children(monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())


MODE = "STATEFRAME_HONEST_SUBMIT_REGRESSION"
OFF_PARITY_BASE = "938e22e10b9d7e140aaa9c96a2fabb7995b6a875"
TEST_ID = "tests/test_value.py::test_value_stays_one"
TASK = "Add a DESCRIPTION constant to pkg/value.py and keep VALUE equal to one."
BREAK_VALUE = step("str_replace", path="pkg/value.py", old_str="VALUE = 1",
                   new_str="VALUE = 2")
FIX_AND_ADD_DESCRIPTION = step(
    "str_replace", path="pkg/value.py", old_str="VALUE = 2",
    new_str='VALUE = 1\nDESCRIPTION = "stable value"',
)
ADD_DESCRIPTION = step(
    "str_replace", path="pkg/value.py", old_str="VALUE = 1",
    new_str='VALUE = 1\nDESCRIPTION = "stable value"',
)


def _repo(tmp_path: Path, *, extra_test: bool = False) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg/__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg/value.py").write_text("VALUE = 1\n", encoding="utf-8")
    source = (
        "from pkg.value import VALUE\n\n"
        "def test_value_stays_one():\n    assert VALUE == 1\n"
    )
    (repo / "tests/test_value.py").write_text(source, encoding="utf-8")
    if extra_test:
        (repo / "tests/test_already_red.py").write_text(
            "from pkg.value import VALUE\n\ndef test_already_red():\n    assert VALUE == 101\n",
            encoding="utf-8",
        )
    return repo


def _run_task(tmp_path: Path, repo: Path, steps: list[dict], **kwargs):
    return _run(
        tmp_path,
        steps,
        switch="off",
        task=TASK,
        repo=repo,
        flags=("--edit", "pkg/value.py"),
        regression_switch=kwargs.pop("regression_switch", "on"),
        **kwargs,
    )


def _payload(run: Path) -> dict:
    return json.loads((run / "engine-result.json").read_text(encoding="utf-8"))["result"]


def test_turn_loop_refuses_regression_then_accepts_model_fix(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(MODE, raising=False)
    repo = _repo(tmp_path)
    result, run, script = _run_task(
        tmp_path,
        repo,
        [BREAK_VALUE, DONE, DONE, FIX_AND_ADD_DESCRIPTION, DONE],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    assert _payload(run)["result"] == "SUBMITTED"
    # The completion skeptic refuses the first claim while the product is red.
    skeptic = [message["content"] for message in script.requests[2]["messages"]
               if message.get("role") == "tool"]
    assert any("completion claim conflicts with a recorded red check" in text for text in skeptic)
    refusal_request = script.requests[3]
    refusal = "\n".join(message.get("content", "") for message in refusal_request["messages"]
                         if message.get("role") == "tool")
    assert "SUBMIT_REGRESSION" in refusal
    assert TEST_ID in refusal
    assert (run / "workspace/pkg/value.py").read_text(encoding="utf-8") == (
        'VALUE = 1\nDESCRIPTION = "stable value"\n'
    )
    events = [row for row in _events(run) if row.get("kind") == "honest_submit_regression"]
    assert [row["submission_status"] for row in events] == ["refused", "accepted"]
    assert events[0]["regression_ids"] == [TEST_ID]


def test_resume_replays_recorded_regression_refusal_before_repair_turn(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(MODE, raising=False)
    repo = _repo(tmp_path)
    calls = tmp_path / "suite-call-count.txt"
    result, run, script = _run_task(
        tmp_path,
        repo,
        [BREAK_VALUE, DONE, DONE, FIX_AND_ADD_DESCRIPTION, DONE],
        pause_before=3,
        honest_suite_count_marker=calls,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    assert calls.read_text(encoding="ascii") == "3"
    assert _payload(run)["result"] == "SUBMITTED"
    initial, = [row for row in measurement_events(run / "attempts" / "1")
                if row.get("kind") == "honest_submit_regression"]
    resumed, = [row for row in measurement_events(run)
                if row.get("kind") == "honest_submit_regression"]
    assert initial["submission_status"] == "refused"
    assert initial["regression_ids"] == [TEST_ID]
    assert resumed["submission_status"] == "accepted"
    assert (run / "workspace/pkg/value.py").read_text(encoding="utf-8") == (
        'VALUE = 1\nDESCRIPTION = "stable value"\n'
    )


def test_turn_loop_ignores_a_test_that_was_red_at_base(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(MODE, raising=False)
    repo = _repo(tmp_path, extra_test=True)
    result, run, script = _run_task(tmp_path, repo, [ADD_DESCRIPTION, DONE])

    assert result.returncode == 1, result.stdout + result.stderr
    script.assert_consumed()
    assert _payload(run)["result"] == "SUBMITTED"
    base, = [row for row in _events(run)
             if row.get("kind") == "honest_submit_base_pass_set_recorded"]
    assert len(base["base_pass_set"]["test_ids"]) == 1
    assert base["base_pass_set"]["test_ids"] == [TEST_ID]
    submissions, = [row for row in _events(run) if row.get("kind") == "honest_submit_regression"]
    assert submissions["submission_status"] == "accepted"
    assert submissions["regression_ids"] == []


def test_turn_loop_accepts_fourth_unchanged_regression_and_discloses_ids(
        tmp_path: Path, monkeypatch):
    monkeypatch.delenv(MODE, raising=False)
    repo = _repo(tmp_path)
    result, run, script = _run_task(
        tmp_path,
        repo,
        [BREAK_VALUE, DONE, DONE, DONE, DONE],
    )

    assert result.returncode == 1, result.stdout + result.stderr
    script.assert_consumed()
    payload = _payload(run)
    assert payload["result"] == "SUBMITTED"
    assert payload["labels"]["final_report"]["honest_submit_regression_ids"] == [TEST_ID]
    events = [row for row in _events(run) if row.get("kind") == "honest_submit_regression"]
    assert [row["submission_status"] for row in events] == [
        "refused", "refused", "refused", "accepted",
    ]
    assert [row["refusal_count"] for row in events] == [1, 2, 3, 3]


def test_resume_reuses_the_recorded_base_pass_set(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(MODE, raising=False)
    calls = tmp_path / "suite-call-count.txt"
    repo = _repo(tmp_path)

    result, run, script = _run_task(
        tmp_path,
        repo,
        [ADD_DESCRIPTION, DONE],
        pause_before=0,
        honest_suite_count_marker=calls,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    script.assert_consumed()
    assert _payload(run)["result"] == "SUBMITTED"
    assert calls.read_text(encoding="ascii") == "2"
    gate_events = [row for row in _events(run) if row.get("kind") == "honest_submit_regression"]
    assert [row["submission_status"] for row in gate_events] == ["accepted"]


def test_switch_off_keeps_request_bytes_at_base(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory,
                                                monkeypatch):
    from tools.adjacent_release import ADJACENT_RELEASE
    from tools.pinned_tree import pinned_tree

    monkeypatch.delenv(MODE, raising=False)
    baseline_root = pinned_tree(ADJACENT_RELEASE, tmp_path_factory) / "src"
    sequences = []
    for name, source_root, profile_root, mode in (
        ("base", baseline_root, baseline_root, None),
        ("off", Path(__file__).resolve().parents[1] / "src",
         Path(__file__).resolve().parents[1] / "src", "off"),
    ):
        case = tmp_path / name
        case.mkdir()
        repo = _repo(case)
        result, run, script = _run_task(
            case,
            repo,
            [ADD_DESCRIPTION, DONE],
            source_root=source_root,
            profile_root=profile_root,
            regression_switch=mode,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        script.assert_consumed()
        assert _payload(run)["result"] == "SUBMITTED"
        sequences.append([path.read_bytes() for path in sorted((run / "wire").glob("*.request.json"))])

    assert sequences[0] and sequences[0] == sequences[1]


def test_off_parity_base_matches_the_requested_stitch_commit():
    assert OFF_PARITY_BASE == "938e22e10b9d7e140aaa9c96a2fabb7995b6a875"
