"""Preserve automatic file selection without treating context as a task."""

import hashlib
import json

import pytest

from stateframe import chat, task_row, workcopy


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("selection")
    (root / "src").mkdir()
    sources = {f"src/x{i:03}.py": "" for i in range(task_row.DECLARE_ALL_LIMIT)}
    sources.update(
        {"archive.py": "38\n", "tests.py": "def test_ok():\n    assert True\n"}
    )
    for path, text in sources.items():
        (root / path).write_text(text)
    return workcopy.WorkCopy(
        root,
        root,
        baseline={
            path: hashlib.sha256(text.encode()).hexdigest()
            for path, text in sources.items()
        },
    )


@pytest.mark.parametrize("kind", ["pytest", "generic"])
@pytest.mark.parametrize(
    ("prompt", "edits", "expected"),
    [
        ("Improve the formatting of what we just made.", [], "archive.py"),
        ("Only edit src/x015.py. Improve its formatting.", [], "src/x015.py"),
        (
            "Improve the formatting of what we just made.",
            ["src/x025.py"],
            "src/x025.py",
        ),
    ],
)
def test_preserve_large_file_selection(workspace, kind, prompt, edits, expected):
    item = {
        "path": "archive.py",
        "status": "added",
        "sha256": workspace.baseline["archive.py"],
    }
    fields = {
        "schema": chat.FACTS_SCHEMA,
        "workspace": "already contains every change listed here (host-verified)",
        "last_outcome": {"engine_result": "SUBMITTED", "tests_after": "UNVERIFIED"},
        "files_changed_since_session_start": [item],
        "tests_written_this_session": [],
    }
    suffix = "\n\nSESSION FACTS:\n" + json.dumps(fields, indent=1, sort_keys=True)
    settings = {"runner_kind": kind, "checks": ["tests.py"], "edit_paths": edits}
    old = task_row.build_row(workspace, task=prompt + suffix, **settings)
    new = task_row.build_row(workspace, task=prompt, scope_context=suffix, **settings)
    assert sorted(old["files"]) == sorted(new["files"]) == [expected]
    for key in (
        "entry",
        "allowed_product_paths",
        "new_file_roots",
        "scoped_edits",
        "test_path",
        "scope_source",
        "protected_test_paths",
        "task_file_scope",
        "declared_check_files",
    ):
        assert old.get(key) == new.get(key)
    assert new["msg"] == prompt
    assert new["task_id"] == "task-" + hashlib.sha256(prompt.encode()).hexdigest()[:12]


@pytest.mark.parametrize("kind", ["pytest", "generic"])
@pytest.mark.parametrize("flag", ["target", "edit_paths"])
@pytest.mark.parametrize("protection", ["all", "task", "off"])
def test_followup_keeps_explicit_host_limits(workspace, kind, flag, protection):
    prompt = "Improve formatting."
    path = "src/x014.py"
    suffix = '\n\nSESSION FACTS:\n{"path": "archive.py"}'
    opts = {
        "runner_kind": kind,
        "checks": ["tests.py"],
        "protect_tests": protection,
        flag: path if flag == "target" else [path],
    }
    row = task_row.build_row(workspace, task=prompt, scope_context=suffix, **opts)
    previous = task_row.build_row(workspace, task=prompt + suffix, **opts)
    for field in (
        "files",
        "allowed_product_paths",
        "new_file_roots",
        "scope_source",
        "task_file_scope",
        "public_tests",
        "protected_test_paths",
        "entry",
    ):
        assert row.get(field) == previous.get(field)
    assert sorted(row["files"]) == [path]
    assert row["new_file_roots"] == []
    with pytest.raises(task_row.TaskRowError, match="conflict with task file scope"):
        task_row.build_row(
            workspace, task="Only edit archive.py.", scope_context=suffix, **opts
        )
