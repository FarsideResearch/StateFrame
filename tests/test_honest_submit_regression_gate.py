from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _stateframe_home import isolated_stateframe_home

import kernel_done_is_submit_authority as submit
import kernel_completion_owner
import kernel_honest_submit_regression as baseline
import kernel_honest_submit_regression_gate as gate
import kernel_protocol_spec
import stateframe.runner as runner
from stateframe import profiles


@pytest.fixture(autouse=True)
def _isolated_stateframe_home_for_children(monkeypatch):
    monkeypatch.setenv("STATEFRAME_HOME", isolated_stateframe_home())


class Journal:
    def __init__(self):
        self.rows = []

    def emit(self, kind, **fields):
        row = {"kind": kind, **fields}
        self.rows.append(row)
        return row

    def events(self):
        return list(self.rows)


class PathJournal(Journal):
    def __init__(self, path):
        super().__init__()
        self.path = path


def _write_archived_event(run_dir: Path, attempt: int, row: dict[str, object]) -> Path:
    journal_dir = run_dir / "attempts" / str(attempt) / "worker" / "measurement-runs" / "0"
    journal_dir.mkdir(parents=True)
    path = journal_dir / "events.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _runtime(root, *, enabled=True):
    return SimpleNamespace(
        owner=SimpleNamespace(root=root),
        journal=Journal(),
        stateframe_honest_submit_regression_mode="on" if enabled else "off",
    )


def _base(test_ids):
    return baseline.BasePassSet(
        test_ids=frozenset(test_ids),
        measured_at="2026-11-28T00:00:00Z",
        timeouts={"test_feature.py": 10.0},
    )


def _suite(monkeypatch, base_pass_set, statuses):
    seen = []

    def load(run):
        seen.append(("load", run))
        return base_pass_set

    def run(root, *, per_file_timeouts):
        seen.append(("run", root, per_file_timeouts))
        return dict(statuses)

    monkeypatch.setattr(baseline, "load_base_pass_set", load)
    monkeypatch.setattr(baseline, "run_existing_suite", run)
    return seen


def test_regression_refusal_names_ids_with_bounded_list_and_count(tmp_path, monkeypatch):
    ids = [f"test_feature.py::test_{index:02d}" for index in range(12)]
    base_pass_set = _base(ids)
    statuses = {test_id: "fail" for test_id in ids}
    runtime = _runtime(tmp_path)
    observations = _suite(monkeypatch, base_pass_set, statuses)

    refusal = submit.pending_decision(runtime, source="model")

    assert not refusal.accepted
    assert refusal.reason_codes == ("SUBMIT_REGRESSION",)
    assert kernel_completion_owner.REFUSAL_DISPOSITIONS["SUBMIT_REGRESSION"] == "edit"
    assert all(test_id in refusal.detail for test_id in ids[:10])
    assert ids[10] not in refusal.detail
    assert "2 more" in refusal.detail
    assert "12 total" in refusal.detail
    assert observations == [
        ("load", runtime), ("run", tmp_path, base_pass_set.timeouts),
    ]
    event = next(row for row in runtime.journal.events()
                 if row["kind"] == "honest_submit_regression")
    assert event["regression_ids"] == ids
    assert event["outcome"] == "refused"
    assert event["refused"] is True and event["accepted"] is False
    assert event["submission_status"] == "refused"
    assert event["base_pass_set_size"] == len(ids)
    assert event["refusal_count"] == 1
    assert "submission_suite_seconds" in event["timings"]


def test_base_red_test_never_blocks_submission(tmp_path, monkeypatch):
    _suite(
        monkeypatch,
        _base(["test_feature.py::test_already_green"]),
        {
            "test_feature.py::test_already_green": "pass",
            "test_feature.py::test_base_red": "fail",
        },
    )
    runtime = _runtime(tmp_path)

    intent = submit.request_submission(runtime, source="model")

    assert intent.accepted
    assert intent.refusal_code == ""
    assert not any(row["kind"] == "honest_submit_regression"
                   and row.get("regression_ids")
                   for row in runtime.journal.events())


def test_skipped_previously_passing_test_does_not_block_submission(tmp_path, monkeypatch):
    test_id = "test_feature.py::test_now_skipped"
    _suite(monkeypatch, _base([test_id]), {test_id: "skip"})
    runtime = _runtime(tmp_path)

    intent = submit.request_submission(runtime, source="model")

    assert intent.accepted
    assert intent.refusal_code == ""


def test_replay_uses_recorded_done_decision_without_rerunning_live_suite(tmp_path, monkeypatch):
    test_id = "test_feature.py::test_timed_out_on_original_attempt"
    runtime = _runtime(tmp_path)
    runtime.current_request_id = "request-before-repair"
    runtime.journal.rows.append({
        "kind": gate.EVENT_KIND,
        "request_id": "request-before-repair",
        "outcome": "refused",
        "submission_status": "refused",
        "regression_ids": [test_id],
        "regression_count": 1,
        "no_progress_refusals": 1,
        "refusal_detail": (
            f"SUBMIT_REGRESSION: baseline-passing tests no longer pass: {test_id} (1 total)."
        ),
    })
    monkeypatch.setattr("kernel_tool_tape._replay_active", True)

    def unexpected(*_args, **_kwargs):
        pytest.fail("full replay reran the current test suite for a recorded done")

    monkeypatch.setattr(baseline, "run_existing_suite", unexpected)

    decision = submit.pending_decision(runtime, source="model")

    assert not decision.accepted
    assert decision.reason_codes == ("SUBMIT_REGRESSION",)
    assert test_id in decision.detail


@pytest.mark.host_sandbox
def test_module_level_importorskip_does_not_regress_previous_test_id(tmp_path, monkeypatch):
    test_id = "tests/test_feature.py::test_now_skipped"
    root = tmp_path / "repo"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "test_feature.py").write_text(
        "import pytest\n"
        "pytest.importorskip('stateframe_missing_module_for_skip_regression')\n"
        "def test_now_skipped(): pass\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STATEFRAME_TEST_PYTHON", sys.executable)
    monkeypatch.setattr(baseline, "load_base_pass_set", lambda _runtime: _base([test_id]))
    runtime = _runtime(root)

    result = gate.assess_submission(runtime)

    assert result is None


def test_replayed_refusal_skips_suite_and_next_live_suite_call_stays_aligned(tmp_path, monkeypatch):
    test_id = "tests/test_feature.py::test_regressed"
    runtime = _runtime(tmp_path)
    runtime.current_request_id = "request-1"
    runtime.journal.rows.append({
        "kind": gate.EVENT_KIND,
        "request_id": "request-1",
        "outcome": "refused",
        "submission_status": "refused",
        "regression_ids": [test_id],
        "regression_count": 1,
        "no_progress_refusals": 1,
        "refusal_detail": f"SUBMIT_REGRESSION: {test_id} (1 total).",
    })
    import kernel_tool_tape

    monkeypatch.setattr(baseline, "load_base_pass_set", lambda _run: _base([test_id]))
    suite_calls = []

    def run(*_args, **_kwargs):
        suite_calls.append(len(suite_calls) + 1)
        return {test_id: "fail"}

    monkeypatch.setattr(baseline, "run_existing_suite", run)
    monkeypatch.setattr(kernel_tool_tape, "_replay_active", True)

    replayed = gate.assess_submission(runtime)

    # Replay serves the recorded decision, so the suite call the original turn made is skipped.
    assert replayed is not None and not replayed.accepted
    assert suite_calls == []

    monkeypatch.setattr(kernel_tool_tape, "_replay_active", False)
    runtime.current_request_id = "request-2"

    live = gate.assess_submission(runtime)

    # The first live suite call after the replayed turn is the first one of this process, and the streak continues.
    assert suite_calls == [1]
    assert live is not None and not live.accepted
    assert live.no_progress_refusals == 2


def test_full_replay_restores_refusal_streak_before_unchanged_submission(
        tmp_path, monkeypatch):
    test_id = "tests/test_feature.py::test_regressed"
    run_dir = tmp_path / "run"
    active_path = run_dir / "worker" / "measurement-runs" / "active" / "events.jsonl"
    active_path.parent.mkdir(parents=True)
    active_path.touch()
    runtime = _runtime(tmp_path)
    runtime.journal = PathJournal(active_path)
    for attempt, refusals in enumerate((1, 2, 3), start=1):
        _write_archived_event(run_dir, attempt, {
            "kind": gate.EVENT_KIND,
            "request_id": f"request-{attempt}",
            "outcome": "refused",
            "regression_ids": [test_id],
            "regression_count": 1,
            "no_progress_refusals": refusals,
            "refusal_detail": f"SUBMIT_REGRESSION: {test_id} (1 total).",
        })
    import kernel_tool_tape

    monkeypatch.setattr(kernel_tool_tape, "_replay_active", True)
    replayed = []
    for attempt in range(1, 4):
        runtime.current_request_id = f"request-{attempt}"
        result = gate.assess_submission(runtime)
        replayed.append(result)
    assert all(result is not None and not result.accepted for result in replayed)

    monkeypatch.setattr(kernel_tool_tape, "_replay_active", False)
    _suite(monkeypatch, _base([test_id]), {test_id: "fail"})
    runtime.current_request_id = "request-4"

    fourth = gate.assess_submission(runtime)

    assert fourth is not None and fourth.accepted
    assert fourth.no_progress_refusals == 3


def test_full_replay_resolves_archived_refusal_blob_refs(tmp_path, monkeypatch):
    from _journal import journal_bytes
    from kernel_measurement import externalize_journal_fields

    ids = tuple(
        f"tests/test_feature.py::test_param[{index:02d}-{'p' * 470}]"
        for index in range(12)
    )
    shown = ", ".join(ids[:10])
    detail = f"SUBMIT_REGRESSION: baseline-passing tests no longer pass: {shown} (+2 more; 12 total)."
    run_dir = tmp_path / "run"
    active_path = run_dir / "worker" / "measurement-runs" / "active" / "events.jsonl"
    active_path.parent.mkdir(parents=True)
    active_path.touch()
    archive_dir = run_dir / "attempts" / "1" / "worker" / "measurement-runs" / "0"
    archive_dir.mkdir(parents=True)
    archive_path = archive_dir / "events.jsonl"
    fields = externalize_journal_fields({
        "kind": gate.EVENT_KIND,
        "request_id": "request-large-refusal",
        "outcome": "refused",
        "regression_ids": list(ids),
        "regression_count": len(ids),
        "no_progress_refusals": 1,
        "refusal_detail": detail,
    }, archive_path)
    archive_path.write_text(json.dumps(fields) + "\n", encoding="utf-8")
    assert b'"$blob"' in journal_bytes(archive_path)

    runtime = _runtime(tmp_path)
    runtime.journal = PathJournal(active_path)
    runtime.current_request_id = "request-large-refusal"
    import kernel_tool_tape

    monkeypatch.setattr(kernel_tool_tape, "_replay_active", True)

    result = gate.assess_submission(runtime)

    assert result is not None and not result.accepted
    assert result.regression_ids == ids
    assert ids[0] in result.refusal_detail and "12 total" in result.refusal_detail


def test_three_no_progress_refusals_then_accept_with_ids_in_final_report(
        tmp_path, monkeypatch):
    test_id = "test_feature.py::test_regressed"
    _suite(monkeypatch, _base([test_id]), {test_id: "fail"})
    runtime = _runtime(tmp_path)

    refusals = [submit.request_submission(runtime, source="model") for _ in range(3)]
    assert all(not intent.accepted for intent in refusals)
    assert all(intent.refusal_code == "SUBMIT_REGRESSION" for intent in refusals)

    accepted = submit.request_submission(runtime, source="model")
    assert accepted.accepted
    assert submit.submission_pending(runtime)
    runtime._honest_submit_regression_final_report = None

    submit.capture_and_seal(
        runtime,
        destination=tmp_path / "sealed",
        task_id="honest-submit-regression",
        sources={"feature.py": "candidate = True\n"},
        parent_sources={"feature.py": "candidate = False\n"},
    )
    final = submit.terminal_from_seal(runtime)
    assert final["final_report"]["honest_submit_regression_ids"] == [test_id]
    assert final["final_report"]["honest_submit_regression_no_progress_refusals"] == 3
    events = [row for row in runtime.journal.events()
              if row["kind"] == "honest_submit_regression"]
    assert [row["outcome"] for row in events] == [
        "refused", "refused", "refused", "accepted_after_no_progress",
    ]


def test_final_report_preserves_long_unique_regression_ids_after_seal(tmp_path, monkeypatch):
    prefix = "test_feature.py::test_parametrized_with_a_shared_prefix_that_is_longer_than_eighty_chars_"
    ids = [f"{prefix}{index:02d}" for index in range(20)]
    base = _base(ids)
    _suite(monkeypatch, base, {test_id: "fail" for test_id in ids})
    runtime = _runtime(tmp_path)

    attempts = [submit.request_submission(runtime, source="model") for _ in range(4)]
    assert [attempt.accepted for attempt in attempts] == [False, False, False, True]
    submit.capture_and_seal(
        runtime,
        destination=tmp_path / "long-id-seal",
        task_id="honest-submit-regression-long-ids",
        sources={"feature.py": "candidate = True\n"},
        parent_sources={"feature.py": "candidate = False\n"},
    )

    final = submit.terminal_from_seal(runtime)

    assert final["final_report"]["honest_submit_regression_ids"] == ids
    assert final["final_report"]["honest_submit_regression_count"] == 20
    assert final["final_report"]["honest_submit_regression_ids_omitted"] == 0


def test_a_larger_regression_set_continues_the_no_progress_streak(tmp_path, monkeypatch):
    first, second, still_green = (
        "test_feature.py::test_first",
        "test_feature.py::test_second",
        "test_feature.py::test_still_green",
    )
    base = _base([first, second, still_green])
    result_sets = iter((
        {first: "fail", second: "pass", still_green: "pass"},
        {first: "fail", second: "fail", still_green: "pass"},
        {first: "fail", second: "fail", still_green: "pass"},
        {first: "fail", second: "fail", still_green: "pass"},
    ))
    _suite(monkeypatch, base, {})
    monkeypatch.setattr(baseline, "run_existing_suite",
                        lambda *_args, **_kwargs: next(result_sets))
    runtime = _runtime(tmp_path)

    attempts = [submit.request_submission(runtime, source="model") for _ in range(4)]

    assert [attempt.accepted for attempt in attempts] == [False, False, False, True]
    events = [row for row in runtime.journal.events()
              if row["kind"] == "honest_submit_regression"]
    assert [row["regression_count"] for row in events] == [1, 2, 2, 2]
    assert [row["refusal_count"] for row in events] == [1, 2, 3, 3]


def test_off_mode_does_not_run_suite_or_add_request_state(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("OFF mode must not inspect the baseline suite")

    monkeypatch.setattr(baseline, "load_base_pass_set", unexpected)
    monkeypatch.setattr(baseline, "run_existing_suite", unexpected)
    runtime = _runtime(tmp_path, enabled=False)

    intent = submit.request_submission(runtime, source="model")

    assert intent.to_dict() == {
        "outcome": "SUBMIT_PENDING", "accepted": True,
        "source": "model", "label": "submitted",
    }
    assert [row["kind"] for row in runtime.journal.events()] == ["done_submit_requested"]


def test_switch_defaults_off_is_profiled_on_and_reaches_engine(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)

    assert not gate.enabled()
    assert runner.OPT_IN_SWITCHES[gate.MODE_ENV] == ("off", "on")
    protocol_switch = next(ref for ref in kernel_protocol_spec._SWITCH_REFS
                           if ref.name == gate.MODE_ENV)
    assert protocol_switch.default == "off"
    # Default off stays out of every shipped profile until an explicit flip.
    assert gate.MODE_ENV not in profiles.load("r2hc3")
    registry = (runner.ENGINE_DIR / "switch-registry.json").read_text(encoding="utf-8")
    assert gate.MODE_ENV in registry


def test_regression_journal_event_is_classified_for_resume_replay():
    from kernel_continuation_restart import resume_event_rejection_reason

    reason = resume_event_rejection_reason("honest_submit_regression")

    assert reason is None
