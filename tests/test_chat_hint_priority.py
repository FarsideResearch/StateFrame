"""The current output wins over an old README only with available edit authority."""

import hashlib
import json

import pytest
from kernel_effects import Effect, Entry, effect_policy_for_run, scan

from stateframe import chat, task_row, workcopy

CHECK = "tests/test_project.py"
GUIDE = "archive/README.md"
REPORT = "reports/today.json"


def current_context():
    return "\n\nSESSION FACTS:\n" + json.dumps(
        {
            "schema": chat.FACTS_SCHEMA,
            "files_changed_since_session_start": [
                {"path": "archive/old.py", "status": "deleted"}
            ],
            "tests_written_this_session": [],
        },
        indent=1,
        sort_keys=True,
    )


def decisions(work, row):
    manifest = scan(work.copy, exclude=lambda _: False)
    policy = effect_policy_for_run(work.copy, row, set(), baseline_manifest=manifest)
    end = Entry("file", 0o644, "d" * 64, 1)
    return {
        path: policy.authorize(Effect(path, "created", None, end))[0]
        for path in (
            REPORT,
            "reports/other.md",
            "archive/old.py",
            "archive/new.md",
            "new.py",
        )
    }


@pytest.fixture
def tree(tmp_path):
    sources = {CHECK: "def test_ok():\n    assert True\n", GUIDE: "Docs\n"}
    for path, text in sources.items():
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_text(text)
    return workcopy.WorkCopy(
        tmp_path,
        tmp_path,
        baseline={
            path: hashlib.sha256(text.encode()).hexdigest()
            for path, text in sources.items()
        },
    )


@pytest.mark.parametrize("kind", ["generic", "pytest"])
@pytest.mark.parametrize("restricted", [False, True])
def test_current_hint_preserves_effects(tree, kind, restricted):
    prompt = "Create reports/today.json."
    context = current_context()
    opts = {
        "runner_kind": kind,
        "checks": [CHECK],
        "target": CHECK,
        "edit_paths": [GUIDE] if restricted else [],
        "protect_tests": "off",
    }
    old = task_row.build_row(tree, task=prompt + context, **opts)
    new = task_row.build_row(tree, task=prompt, scope_context=context, **opts)
    assert old["entry"]["path"] == GUIDE
    assert old["scoped_edits"] == new["scoped_edits"] == restricted
    assert old["files"] == new["files"]
    if restricted:
        assert new["allowed_product_paths"] == old["allowed_product_paths"]
        assert new["new_file_roots"] == old["new_file_roots"] == []
    else:
        assert new["entry"]["path"] == REPORT
    assert decisions(tree, old) == decisions(tree, new)
    assert decisions(tree, new)[REPORT] == (not restricted)


@pytest.mark.parametrize("kind", ["generic", "pytest"])
def test_read_reference_cannot_activate_prior_path(tree, kind):
    prompt = "Read tests/test_project.py and report its purpose."
    context = current_context()
    opts = {
        "runner_kind": kind,
        "checks": [CHECK],
        "edit_paths": [CHECK],
        "protect_tests": "off",
    }
    for request in (
        {"task": prompt + context},
        {"task": prompt, "scope_context": context},
    ):
        with pytest.raises(task_row.TaskRowError, match="starting file"):
            task_row.build_row(tree, **request, **opts)
