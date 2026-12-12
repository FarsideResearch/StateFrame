"""No-check tasks end to end: an empty folder starts, the host verifies, attested items are labelled."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from acceptance._support import read_measurement_events, run_case
from stateframe import profiles

pytestmark = pytest.mark.host_sandbox
TASK = "Write a short doc explaining what a minion run is"


def test_empty_tree_file_set_accepts_an_empty_entry_hint():
    from probes.react_repair import FileSet

    fileset = FileSet.from_row({
        "tier": "USER-REPO", "runner_kind": "generic", "files": {}, "scoped_edits": False,
        "scope_source": "whole_repo", "entry": {"path": "", "fn": ""}, "path": "", "rel": "",
        "new_file_roots": [], "allowed_product_paths": [],
    })
    assert fileset.entry_path is None and fileset.primary_path is None


def test_non_empty_whole_repo_row_still_requires_a_declared_entry():
    from probes.react_repair import FileSet

    with pytest.raises(ValueError):
        FileSet.from_row({
            "tier": "USER-REPO", "runner_kind": "generic", "scoped_edits": False,
            "files": {"a.md": {"parent_src": "x\n"}}, "scope_source": "whole_repo",
            "entry": {"path": "", "fn": ""}, "path": "", "rel": "",
        })


def _script(path: Path, steps: list[dict]) -> str:
    path.write_text(json.dumps({"model": "scripted", "tokenize": {"mode": "ok"}, "steps": steps}))
    return str(path)


def _profile(root: Path, **switches: str) -> str:
    path = root / "profile.json"
    path.write_text(json.dumps({"schema": "stateframe-product-profile/1",
                                "switches": {**profiles.load(profiles.LOCAL), **switches}}))
    return str(path)


def _steps():
    create = {"tool": "file_create", "arguments": {
        "path": "minion.md", "content": "# Minion runs\n\nA minion run is one bounded task.\n"}}
    done = {"tool": "done", "arguments": {"summary": "Wrote minion.md."}}
    marked = {"tool": "done", "arguments": {"summary": "acc-1: met - minion.md explains it"}}
    return [create, done, marked]


def test_empty_folder_runs_and_reports_acceptance(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    case = run_case(tmp_path, _script(tmp_path / "s.json", _steps()), repo=repo, task=TASK,
                    flags=("--shell", "off"), default_test_cmd=False)
    summary = case.summary
    assert summary is not None, case.process.stdout + case.process.stderr
    assert summary["engine_result"] == "SUBMITTED", summary.get("engine_terminal")
    assert summary["check_source"] == "acceptance"
    block = summary["acceptance"]
    assert block["host_total"] == block["host_passed"] == 1  # parses(minion.md)
    assert block["attested"] == 1
    attested = [item for item in block["items"] if item["verify"] == "attested"]
    assert attested[0]["label"] == "attested (model self-review, not host-verified)"
    assert attested[0]["self_review"]["met"] is True
    assert summary["check_outcome"] == "pass"
    assert summary["verification"] == "host-verified 1/1; attested 1 (model self-review, not host-verified)"
    assert case.process.returncode == 0
    assert (case.run_dir / "acceptance.jsonl").is_file()
    assert "Self-review before submit" in case.transcript


@pytest.mark.parametrize(("budget_unit", "limit"), [
    ("decision", 2), ("response", 2), ("decision", 3), ("response", 3), ("response", 0),
])
def test_acceptance_submits_at_the_budget_boundary(tmp_path, budget_unit, limit):
    repo = tmp_path / "repo"
    repo.mkdir()
    steps = _steps()[:2] if limit == 2 else _steps()
    case = run_case(
        tmp_path, _script(tmp_path / "budget.json", steps), repo=repo, task=TASK,
        flags=("--shell", "off", "--profile", _profile(tmp_path, STATEFRAME_BUDGET_UNIT=budget_unit),
               "--max-turns", str(limit)), default_test_cmd=False,
    )
    summary = case.summary
    assert summary is not None, case.process.stdout + case.process.stderr
    assert summary["engine_result"] == "SUBMITTED", summary.get("engine_terminal")
    assert case.process.returncode == 0 and len(case.requests) == len(steps)
    assert summary["acceptance"]["host_total"] == summary["acceptance"]["host_passed"] == 1
    attested, = [item for item in summary["acceptance"]["items"] if item["verify"] == "attested"]
    if limit == 2:
        assert attested["self_review"]["met"] is None
        assert "Self-review before submit" not in case.transcript
    else:
        assert attested["self_review"]["met"] is True
        assert "Self-review before submit" in case.transcript


def test_switch_off_keeps_the_unverified_no_check_result(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Existing docs\n")
    steps = _steps()[:2]
    case = run_case(tmp_path, _script(tmp_path / "s.json", steps), repo=repo, task=TASK,
                    flags=("--shell", "off", "--profile",
                           _profile(tmp_path, STATEFRAME_TASK_ACCEPTANCE="off")),
                    default_test_cmd=False)
    summary = case.summary
    assert summary is not None, case.process.stdout + case.process.stderr
    assert summary["check_source"] == "none" and "acceptance" not in summary
    assert summary["verification"] == "unverified: review the diff"
    assert not (case.run_dir / "acceptance.jsonl").exists()
    assert "Self-review before submit" not in case.transcript
    assert summary["files_changed"] == ["minion.md"]


@pytest.mark.parametrize("edit_existing", [False, True], ids=["new-file", "existing-file"])
def test_nonempty_no_check_candidate_is_reviewed(tmp_path, edit_existing):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Existing docs\n")
    steps = _steps()[:2]
    path = "minion.md"
    if edit_existing:
        path = "README.md"
        steps[0] = {"tool": "str_replace", "arguments": {
            "path": path, "old_str": "# Existing docs", "new_str": "# Minion runs"}}
    # A returned negative answer must survive submission as a model mark.
    steps += [{"tool": "done", "arguments": {"summary": summary}} for summary in (
        "acc-1: unmet - the explanation needs detail", "Submitting the draft")]
    case = run_case(tmp_path, _script(tmp_path / "s.json", steps), repo=repo, task=TASK,
                    flags=("--shell", "off"), default_test_cmd=False)
    summary = case.summary
    assert summary is not None, case.process.stdout + case.process.stderr
    assert summary["engine_result"] == "SUBMITTED"
    assert summary["files_changed"] == [path] and f"+++ b/{path}\n" in case.diff
    assert (repo / "README.md").read_text() == "# Existing docs\n"
    assert not (repo / "minion.md").exists()
    assert summary["check_source"] == "acceptance" and summary["check_outcome"] == "pass"
    assert summary["acceptance"]["host_total"] == summary["acceptance"]["host_passed"] == 1
    attested, host = summary["acceptance"]["items"]
    assert host["path"] == path and host["passed"] is True
    assert attested["passed"] is None
    assert attested["self_review"] == {"met": False, "note": "the explanation needs detail"}
    assert sum("Self-review before submit" in str(request) for request in case.requests) >= 1
    events = [row for row in read_measurement_events(case.run_dir)
              if row.get("kind") == "task_acceptance_review"]
    assert [row["phase"] for row in events] == ["checklist", "marks", "submitted"]
