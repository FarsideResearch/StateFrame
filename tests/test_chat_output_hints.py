"""Existing implicit output hints survive session separation on either builder."""

import hashlib

import pytest

from stateframe import chat, task_row, workcopy


@pytest.mark.parametrize("kind", ["pytest", "generic"])
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("removed", "tool.py"),
        ("unrecognized", "Landing.vue"),
        ("internal", "Landing.vue"),
        ("new", "fresh.py"),
        ("restricted", "fresh.py"),
        ("protected", ""),
        ("discovery", "Landing.vue"),
    ],
)
def test_followup_output_hints(tmp_path, kind, mode, expected):
    prompt = "Run the checks again and report the result."
    session = chat.Session(tmp_path, tmp_path, None)
    session.start_snapshot.mkdir()
    root = session.copy
    root.mkdir()
    existing = {"tests.py": "def test_smoke():\n    assert True\n"}
    if mode == "internal":
        existing["_support.py"] = "pass\n"
    if mode == "discovery":
        existing.update(
            {f"x{i:03}.py": "" for i in range(task_row.DECLARE_ALL_LIMIT + 1)}
        )
    for path, text in existing.items():
        (root / path).write_text(text)
        (session.start_snapshot / path).write_text(text)
    if mode == "removed":
        changed = "tool.py"
        (session.start_snapshot / changed).write_text("pass\n")
    else:
        changed = "test_layout.py" if mode == "protected" else "Landing.vue"
        existing[changed] = "pass\n"
        (root / changed).write_text(existing[changed])
    if mode == "new":
        prompt = "Create fresh.py."
    if mode == "restricted":
        prompt = "Only edit fresh.py. Write a greeting there."
    session.history.append(
        chat.TaskRecord(
            "Earlier job", "SUBMITTED", False, [changed], "old", "unused", True
        )
    )
    public = session.task_text(prompt)
    assert changed in public
    work = workcopy.WorkCopy(
        root,
        root,
        baseline={
            path: hashlib.sha256(text.encode()).hexdigest()
            for path, text in existing.items()
        },
    )
    opts = {"runner_kind": kind, "checks": ["tests.py"]}
    new = {"task": prompt, "scope_context": public[len(prompt) :]}
    if mode == "protected" and kind == "pytest":
        for fields in ({"task": public}, new):
            with pytest.raises(task_row.TaskRowError, match="public starting file"):
                task_row.build_row(work, **opts, **fields)
        return
    before = task_row.build_row(work, task=public, **opts)
    after = task_row.build_row(work, **new, **opts)
    assert before["path"] == after["path"] == expected
    if mode == "discovery":
        assert before["scope_source"] == "discovery"
    if mode == "restricted":
        assert before["task_file_scope"] == ["fresh.py"]
    assert after["msg"] == prompt
    for key in ("msg", "sha", "task_id"):
        before.pop(key)
        after.pop(key)
    assert before == after
