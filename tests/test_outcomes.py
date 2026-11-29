"""Outcome receipt recovery from durable subframe completion evidence."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from stateframe import outcomes, runner
from stateframe.engine.kernel_parallel_records import CheckReceipt
from stateframe.otel import operations


@pytest.mark.parametrize("terminal,expected,code", [
    ({"result": "STALLED"}, "stalled", 1),
    ({"result": "unrecognized"}, "missing_result", 2),
    (None, "missing_result", 2),
])
def test_stall_and_missing_result_preserve_their_public_outcomes(tmp_path, terminal, expected, code):
    if terminal is not None:
        (tmp_path / "engine-result.json").write_text(json.dumps({"result": terminal}))
    summary = {"engine_terminal": outcomes.terminal_receipt(tmp_path), "child_exit_code": 0}
    summary.update(outcomes.project(summary))
    assert summary["runtime_outcome"] == expected
    assert outcomes.exit_code(summary) == code
    assert outcomes.resume_hint_applies(summary)


@pytest.mark.parametrize("overrides,host,runtime,code", [
    ({"child_exit_code": 7}, {}, "engine_error", 2),
    ({"candidate_error": "unreadable candidate"}, {}, "engine_error", 2),
    ({}, {"cancelled": True}, "cancelled", 130),
    ({}, {"timed_out": True}, "budget_stop", 1),
])
def test_stall_preserves_host_error_and_stop_precedence(overrides, host, runtime, code):
    summary = {"engine_terminal": {"result": "STALLED"}, "child_exit_code": 0, **overrides}
    summary.update(outcomes.project(summary, **host))
    assert summary["runtime_outcome"] == operations.terminal_fields(summary)[0] == runtime
    assert outcomes.exit_code(summary) == code


@pytest.mark.parametrize("prior", [None, "missing_result", "unknown", "stalled"])
def test_telemetry_recognizes_stalls_in_saved_and_current_results(prior):
    summary = {"engine_terminal": {"result": "STALLED"}, "check_outcome": "no_progress"}
    if prior is not None:
        summary["runtime_outcome"] = prior
    runtime, check, _, delivery, _, _, error = operations.terminal_fields(summary)
    assert (runtime, check, error) == ("stalled", "no_progress", False)
    assert operations.outcome_for(runtime, check, delivery, "STALLED") == "incomplete"
    assert operations.terminal_fields({"check_outcome": "no_progress"})[0] == "missing_result"


@pytest.mark.parametrize("limit,expected", [(2, "USER_LIMIT_REACHED"),
                                           (0, "RESPONSE_BUDGET_EXHAUSTED"),
                                           (None, "RESPONSE_BUDGET_EXHAUSTED")])
def test_configured_turn_limit_has_its_own_product_terminal(tmp_path, limit, expected):
    terminal = {"result": "RESPONSE_BUDGET_EXHAUSTED"}
    (tmp_path / "engine-result.json").write_text(json.dumps({"result": terminal}))
    (tmp_path / "spec.json").write_text(json.dumps({"max_turns": limit}))

    summary = runner.summarize(tmp_path, 0)

    assert summary["engine_result"] == terminal["result"]
    assert summary["engine_terminal"]["result"] == expected
    if limit:
        assert summary["engine_terminal"]["reason_code"] == expected
    assert outcomes.project({**summary, "child_exit_code": 0})["runtime_outcome"] == "budget_stop"


def _write_auto_finished_submission(run: Path, *, artifact_digest: str,
                                    seal_id: str) -> dict[str, object]:
    journal = run / "worker" / "measurement-runs" / "one" / "events.jsonl"
    journal.parent.mkdir(parents=True)
    receipt = CheckReceipt(
        "r" * 64, "p" * 64, "h" * 64, "e" * 64, "policy",
        "PASS", None, (), str(run / "check-evidence.txt"), "pytest exit 0",
    ).to_json()
    source_map_root = run / "worker" / "results" / "react_final" / "execution"
    source_map_root.mkdir(parents=True)
    source_map_path = source_map_root / "source_map.json"
    source_map_path.write_text(json.dumps({"files": {"pkg/a.py": "VALUE = 2\n"}}),
                               encoding="utf-8")
    events = [
        {"kind": "subframe_auto_finished", "check_receipt": receipt},
        {"kind": "subframe_final_sources",
         "artifact_digest": artifact_digest, "source_map_path": str(source_map_path),
         "final_source_paths": ["pkg/a.py"]},
        {"kind": "done_sealed", "stored": True, "source": "host",
         "seal_id": seal_id, "artifact_digest": artifact_digest},
        {"kind": "done_submission_stored", "stored": True,
         "artifact_digest": artifact_digest},
    ]
    journal.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return receipt


@pytest.mark.parametrize("has_terminal_file", [False, True], ids=["journal-fallback", "terminal-enrichment"])
def test_terminal_receipt_preserves_auto_finish_check_receipt(
        tmp_path: Path, has_terminal_file: bool) -> None:
    run = tmp_path / "run"
    artifact_digest = "sha256:" + "a" * 64
    seal_id = "sha256:" + "b" * 64
    receipt = _write_auto_finished_submission(
        run, artifact_digest=artifact_digest, seal_id=seal_id)
    if has_terminal_file:
        (run / "engine-result.json").write_text(json.dumps({"result": {
            "result": "SUBMITTED",
            "submission": {"stored": True, "seal_id": seal_id,
                           "artifact_digest": artifact_digest},
        }}), encoding="utf-8")

    terminal = outcomes.terminal_receipt(run)

    assert terminal["result"] == "SUBMITTED"
    assert terminal["check_receipt"] == receipt
    assert terminal["source_map_path"] == str(
        run / "worker" / "results" / "react_final" / "execution" / "source_map.json")
    assert terminal["final_source_paths"] == ["pkg/a.py"]


def test_terminal_receipt_does_not_borrow_check_from_another_seal(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_auto_finished_submission(
        run, artifact_digest="sha256:" + "a" * 64,
        seal_id="sha256:" + "b" * 64)
    (run / "engine-result.json").write_text(json.dumps({"result": {
        "result": "SUBMITTED",
        "submission": {"stored": True, "seal_id": "sha256:" + "d" * 64,
                       "artifact_digest": "sha256:" + "c" * 64},
    }}), encoding="utf-8")

    terminal = outcomes.terminal_receipt(run)

    assert terminal["result"] == "SUBMITTED"
    assert "check_receipt" not in terminal
    assert "source_map_path" not in terminal
    assert "final_source_paths" not in terminal


def test_recovered_partial_summary_includes_externalized_unchanged_paths(tmp_path: Path) -> None:
    from kernel_done_is_submit_authority import seal_submission
    from kernel_measurement import AuditJournal

    run = tmp_path / "run"
    journal = AuditJournal(run / "worker" / "measurement-runs", "task", {})
    runtime = SimpleNamespace(journal=journal, stateframe_done_is_submit_mode="on")
    directory = "pkg/update_checker/providers/integration/continuous_delivery/"
    unchanged_paths = [f"{directory}feature_{index:02d}_{'extension_' * 6}config.py" for index in range(35)]
    labels = {"certification": "unverified", "public_change_coverage": {
        "status": "outstanding", "unchanged_paths": unchanged_paths,
    }}
    digest = "sha256:" + "a" * 64
    seal_submission(runtime, source="model", artifact_digest_value=digest, label="partial",
                    artifact_stored=True, labels=labels)
    journal.emit("done_submission_stored", source="model", label="partial", outcome="PARTIAL",
                 artifact_digest=digest, stored=True)
    sealed, = [row for line in journal.path.read_text().splitlines()
               if (row := json.loads(line))["kind"] == "done_sealed"]
    assert "$blob" in sealed["labels"]
    assert not (run / "engine-result.json").exists()

    terminal = outcomes.terminal_receipt(run)
    summary = outcomes.project({"engine_terminal": terminal, "candidate_captured": True,
                               "candidate_artifact_digest": digest, "child_exit_code": -9})
    assert terminal["result"] == "PARTIAL"
    assert summary["runtime_outcome"] == "partial"
    assert summary["check_outcome"] == "unverified"
    assert summary.get("public_change_coverage", {}).get("unchanged_paths") == unchanged_paths
