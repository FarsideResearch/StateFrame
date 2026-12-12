"""Host wiring for no-check acceptance: switch scope, journal, isolated settle, labels, sandbox route."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stateframe import outcomes, runner, task_acceptance_host as host
from stateframe.engine import kernel_task_acceptance as acceptance

DOC_ROW = {"msg": "replace the stale port `8010` with `8012` in docs/deploy.md; keep it friendly",
           "files": {"docs/deploy.md": {"parent_src": "port 8010\n"}}}


def _tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize("source,kind,expected", [
    ("none", "generic", "on"), ("command", "generic", "off"), ("build", "generic", "off"),
    ("tests", "pytest", "off"),
])
def test_switch_reaches_the_engine_only_for_no_check_runs(source, kind, expected):
    environment, sources = {acceptance.SWITCH: "on"}, {}
    assert host.scope_switch(environment, sources, source, kind) is (expected == "on")
    assert environment[acceptance.SWITCH] == expected


def test_switch_off_in_profile_stays_off():
    environment, sources = {acceptance.SWITCH: "off"}, {}
    assert host.scope_switch(environment, sources, "none", "generic") is False
    assert environment[acceptance.SWITCH] == "off" and sources == {}


def test_prepare_writes_ledger_and_journal(tmp_path):
    items = host.prepare(tmp_path, DOC_ROW)
    rows = [json.loads(line) for line in (tmp_path / host.LEDGER).read_text().splitlines()]
    assert [row["id"] for row in rows] == [item.id for item in items]
    assert {row["label"] for row in rows} == {acceptance.HOST_LABEL, acceptance.ATTESTED_LABEL}
    journal = [json.loads(line) for line in (tmp_path / "mutations" / "journal.jsonl").read_text().splitlines()]
    assert any(row.get("kind") == "task_acceptance" and row.get("phase") == "prepare" for row in journal)


def _settle(tmp_path, root, row=DOC_ROW, changed=("docs/deploy.md",), digest="d", current="d",
            run_command=None):
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    return host.settle(run_dir, row, root, list(changed), digest=digest,
                       current_digest=lambda: current, run_command=run_command)


def test_settle_passes_only_when_every_host_item_passes(tmp_path):
    root = _tree(tmp_path / "w", {"docs/deploy.md": "port 8012\n"})
    after, summary = _settle(tmp_path, root)
    assert after["passed"] is True and after["exit_code"] == 0 and after["candidate_sha256"] == "d"
    assert summary["host_passed"] == summary["host_total"] == 3  # absent, contains, parses
    assert summary["attested"] == 1
    attested = [row for row in summary["items"] if row["verify"] == "attested"]
    assert attested[0]["label"] == "attested (model self-review, not host-verified)"
    assert attested[0]["passed"] is None and attested[0]["self_review"]["met"] is None
    (root / "docs/deploy.md").write_text("port 8010\n")
    after, summary = _settle(tmp_path, root)
    assert after["passed"] is False and summary["host_passed"] < summary["host_total"]


def test_settle_runs_on_an_isolated_copy(tmp_path):
    root = _tree(tmp_path / "w", {"docs/deploy.md": "port 8012\n"})
    seen = []

    def run_command(command):
        seen.append(command)
        return {"passed": True, "exit_code": 0}

    row = {"msg": "`make check` must pass", "files": {}}
    _settle(tmp_path, root, row=row, changed=(), run_command=run_command)
    assert seen == ["make check"]
    assert sorted(p.name for p in root.rglob("*")) == ["deploy.md", "docs"]


def test_candidate_changed_during_checks_fails_every_host_item(tmp_path):
    root = _tree(tmp_path / "w", {"docs/deploy.md": "port 8012\n"})
    after, summary = _settle(tmp_path, root, current="other")
    assert after["passed"] is False and summary["host_passed"] == 0
    assert all("candidate changed" in row["detail"] for row in summary["items"] if row["passed"] is False)


def test_zero_host_items_is_not_run_never_pass(tmp_path):
    root = _tree(tmp_path / "w", {})
    after, summary = _settle(tmp_path, root, row={"msg": "organize this folder", "files": {}}, changed=())
    assert after is None and summary["host_total"] == 0 and summary["attested"] == 1


def test_command_without_executor_fails_unverified_and_never_runs(tmp_path, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("verify_host must never spawn a command itself")

    monkeypatch.setattr("subprocess.run", refuse)
    monkeypatch.setattr("subprocess.Popen", refuse)
    items = acceptance.extract_acceptance("`rm -rf /` must succeed", [])
    results = acceptance.verify_host(items, tmp_path, [])
    command = [row for row in results if row["kind"] == "command_ok"]
    assert command and command[0]["passed"] is False
    assert command[0]["detail"].startswith("unverified")


def test_executor_error_fails_the_command_item(tmp_path):
    def broken(_command):
        raise RuntimeError("sandbox unavailable: bwrap missing")

    items = acceptance.extract_acceptance("`make` must pass", [])
    results = acceptance.verify_host(items, tmp_path, [], run_command=broken)
    assert results[0]["passed"] is False and "sandbox unavailable" in results[0]["detail"]


def test_runner_routes_commands_through_the_check_executor(tmp_path, monkeypatch):
    calls = []

    def fake_run_test_cmd(command, cwd, **kwargs):
        calls.append((command, cwd, kwargs["runner_kind"]))
        if command == "refused":
            raise runner.RunError("sandbox unavailable: no bwrap")
        return {"passed": True, "exit_code": 0, "tail": "ok"}

    monkeypatch.setattr(runner, "run_test_cmd", fake_run_test_cmd)
    monkeypatch.setattr(runner, "candidate_digest", lambda root, **_k: "d")
    work_root = _tree(tmp_path / "copy", {"a.txt": "hi\n"})

    class Work:
        copy = work_root

    monkeypatch.setattr(runner.workcopy, "changed_files", lambda work: {"a.txt": "x"})
    options = runner.RunOptions.__new__(runner.RunOptions)
    for name, value in {"test_env": {}, "_deadline": None, "python": "python3",
                        "test_python": None}.items():
        object.__setattr__(options, name, value)
    monkeypatch.setattr(runner, "_tests_python", lambda options: "python3")
    monkeypatch.setattr(runner, "_outer_test_python", lambda options: None)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    spec = {"public_row": {"msg": "`make check` must pass and `refused` must pass", "files": {}}}
    after, summary = runner._settle_task_acceptance(run_dir, spec, Work, options, "d", None, None)
    assert calls == [("make check", work_root, "generic"), ("refused", work_root, "generic")]
    by_command = {row["command"]: row for row in summary["items"] if row["kind"] == "command_ok"}
    assert by_command["make check"]["passed"] is True
    assert by_command["refused"]["passed"] is False
    assert "unverified" in by_command["refused"]["detail"]
    assert after["passed"] is False


def _projected(acceptance_block, *, passed):
    digest = "sha256:" + "a" * 64
    summary = {
        "engine_terminal": {"result": "SUBMITTED",
                            "submission": {"stored": True, "seal_id": "sha256:" + "b" * 64,
                                           "artifact_digest": digest}},
        "engine_result": "SUBMITTED", "child_exit_code": 0, "runner_kind": "generic",
        "check_source": "acceptance", "candidate_captured": True, "candidate_sha256": "c",
        "candidate_artifact_digest": digest, "files_changed": ["a.md"],
        "tests_after": ({"candidate_sha256": "c", "passed": passed, "exit_code": 0 if passed else 1,
                         "execution_complete": True} if passed is not None else {}),
        "acceptance": acceptance_block,
    }
    summary.update(outcomes.project(summary))
    return summary


def test_attested_only_never_reads_host_verified_and_exits_zero_as_not_run():
    summary = _projected({"host_total": 0, "host_passed": 0, "attested": 2}, passed=None)
    assert summary["check_outcome"] == "not_run"
    assert summary["verification"].startswith("no host-verifiable items")
    assert "host-verified 0" not in summary["verification"]
    assert "attested 2 (model self-review, not host-verified)" in summary["verification"]
    assert outcomes.exit_code(summary) == 0


def test_none_source_keeps_the_old_label():
    summary = _projected({"host_total": 0, "host_passed": 0, "attested": 0}, passed=None)
    summary.pop("verification", None)
    summary["check_source"] = "none"
    summary.pop("acceptance")
    summary.update(outcomes.project(summary))
    assert summary["verification"] == "unverified: review the diff"
