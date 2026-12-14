"""Output hint parity for each test protection mode, even with only tests remaining."""

import hashlib

import pytest

from stateframe import chat, task_row, workcopy


@pytest.mark.parametrize("protection", ["all", "task", "off"])
@pytest.mark.parametrize("kind", ["generic", "pytest"])
def test_no_accepted_product_files_with_declared_checks(tmp_path, kind, protection):
    session = chat.Session(tmp_path, tmp_path, None)
    checks = "test_check.py"
    raw = b"def test_check():\n    assert True\n"
    for root in (session.start_snapshot, session.copy):
        root.mkdir()
        (root / checks).write_bytes(raw)
    (session.start_snapshot / "tool.py").write_text("pass\n")
    session.history.append(
        chat.TaskRecord(
            "A prior change", "SUBMITTED", False, ["tool.py"], "prior", "unused", True
        )
    )
    prompt = "Run the checks again."
    public = session.task_text(prompt)
    opts = {"runner_kind": kind, "protect_tests": protection}
    if kind == "generic":
        opts["test_command"] = ("pytest",)
    else:
        opts["checks"] = [checks]
    work = workcopy.WorkCopy(
        session.copy, session.copy, baseline={checks: hashlib.sha256(raw).hexdigest()}
    )
    before = task_row.build_row(work, task=public, **opts)
    after = task_row.build_row(
        work, task=prompt, scope_context=public[len(prompt) :], **opts
    )
    assert before["path"] == after["path"] == "tool.py"
    for field in (
        "files",
        "allowed_product_paths",
        "protected_test_paths",
        "new_file_roots",
        "scope_source",
        "test_file_paths",
        "public_tests",
    ):
        assert before.get(field) == after.get(field)
