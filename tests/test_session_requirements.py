"""The caller may provide a task that looks exactly like the current state record."""

import json

import kernel_bounded_http
import pytest
from kernel_information_policy import InformationPolicy
from kernel_task_acceptance import extract_acceptance
from kernel_task_acceptance_review import attested_items

from stateframe import chat, runner, task_acceptance_host
from stateframe.endpoint import Endpoint


def fixture(tmp_path, monkeypatch, history):
    monkeypatch.setattr(
        kernel_bounded_http, "bounded_json_probe", lambda *a, **k: (404, {})
    )
    opts = runner.RunOptions(
        repo=tmp_path / "repo",
        task="",
        endpoint=Endpoint("http://127.0.0.1:1/v1", "scripted"),
        quiet=True,
        runner_kind="generic",
        check_source="none",
        no_project_hooks=True,
        tool_settings=runner.ToolSettings(
            shell="off", run_env=False, git_tool=False, shell_network="none"
        ),
    )
    opts.repo.mkdir()
    (opts.repo / "guide.md").write_text("Index\n")
    session = chat.Session(opts.repo, tmp_path / "session", opts)
    session.start()
    if history:
        (session.copy / "archive.txt").write_text("Stable\n")
        session.history.append(
            chat.TaskRecord(
                "OLDER_REQUEST",
                "SUBMITTED",
                True,
                ["archive.txt"],
                "OLDER_DIFF",
                "unused",
                True,
                check_outcome="pass",
                test_execution_evidence=False,
            )
        )
    session.history.append(
        chat.TaskRecord(
            "REJECTED_REQUEST",
            "FAILED",
            False,
            ["missing.txt"],
            "REJECTED_DIFF",
            "unused",
            False,
        )
    )
    return session


def prepared(session, text, monkeypatch):
    records = []

    def stop(opts, printer):
        records.append(runner.prepare(opts, printer=lambda *a: None))
        raise runner.RunError("stopped in test before dispatch")

    monkeypatch.setattr(chat, "run", stop)
    record = session.run_task(text)
    assert not record.kept and record.error and "stopped in test" in record.error
    path, work, spec = records[0]
    return path, work, spec["public_row"]


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("literal", [False, True])
def test_followup_only_current_request_defines_acceptance(
    tmp_path, monkeypatch, history, literal
):
    session = fixture(tmp_path, monkeypatch, history)
    prompt = "  Create badge.txt for a café."
    if literal:
        sample = session.facts() or {"schema": chat.FACTS_SCHEMA}
        prompt += "\n\nSESSION FACTS:\n" + json.dumps(sample, indent=1, sort_keys=True)
    prompt += '\n\nThe badge.txt must contain "autumn".  '
    facts = session.facts()
    run, work, row = prepared(session, prompt, monkeypatch)
    assert row["msg"] == prompt.strip()
    current = [
        i.as_dict() for i in extract_acceptance(prompt.strip(), sorted(row["files"]))
    ]
    prepared_items = [
        json.loads(s) for s in (run / "acceptance.jsonl").read_text().splitlines()
    ]
    assert current == [
        {k: v for k, v in i.items() if k not in ("phase", "schema")}
        for i in prepared_items
    ]
    assert [i.as_dict() for i in attested_items(row)] == [
        i for i in current if i["verify"] == "attested"
    ]
    policy = InformationPolicy(
        {
            **row,
            "information_policy": {
                "information_policy_version": "information-policy/1",
                "initial_oracle_symptom": "OFF",
                "live_grader_feedback": "FINAL_ONLY",
                "target_disclosure": "PUBLIC_PATHS_UNLOCALIZED",
            },
        }
    )
    worker = policy.worker_row({**row, "discarded_annotation": "EXTRA"})
    assert "discarded_annotation" not in worker
    assert worker.get("_bridge_ordinary_brief", row["msg"]) == session.task_text(
        prompt.strip()
    )
    assert all(
        s not in str(worker)
        for s in (
            "OLDER_REQUEST",
            "REJECTED_REQUEST",
            "OLDER_DIFF",
            "REJECTED_DIFF",
            "missing.txt",
        )
    )
    assert session.facts() == facts
    (work.copy / "badge.txt").write_text("spring\n")
    after, audit = task_acceptance_host.settle(
        run,
        row,
        work.copy,
        ["badge.txt"],
        digest=runner.candidate_digest(work.copy),
        current_digest=lambda: runner.candidate_digest(work.copy),
        run_command=None,
    )
    assert after["passed"] is False
    assert [i["literal"] for i in audit["items"] if i["passed"] is False] == ["autumn"]
