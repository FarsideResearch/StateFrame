"""No-check tasks: the generic row must build for any workspace shape, never refuse for lack of files."""
from __future__ import annotations

from pathlib import Path

from stateframe.task_row import build_row
from stateframe.workcopy import create


def _work(root: Path, files: dict[str, str]):
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return create(repo, root / "copy")


def _generic(work, task):
    return build_row(work, task=task, runner_kind="generic", protect_tests="off")


def test_empty_folder_with_no_named_path_builds_a_row(tmp_path):
    work = _work(tmp_path, {})
    row = _generic(work, "Write a short doc explaining what a minion run is")
    assert row["runner_kind"] == "generic"
    # entry is a hint only: empty/None means "new work in an empty tree".
    assert not row["entry"]["path"]
    assert row["files"] == {}


def test_empty_folder_row_permits_creating_new_files(tmp_path):
    work = _work(tmp_path, {})
    row = _generic(work, "Write a short doc explaining what a minion run is")
    # No allowed-roots restriction that would forbid a brand new top-level file.
    # scoped_edits False is the engine's "whole workspace" contract (kernel_effects edit_scope None).
    assert row["scoped_edits"] is False
    from probes.react_repair import _is_product_path
    assert _is_product_path("doc.md", row)
    assert _is_product_path("guide/minion.md", row)
    assert not _is_product_path(".git/config", row)
    assert row["protected_test_paths"] == []
    assert "task_file_scope" not in row  # no path was named; the model chooses


def test_notes_folder_builds(tmp_path):
    work = _work(tmp_path, {"notes.txt": "teh quick brown fox\n"})
    row = _generic(work, "fix the spelling, keep the layout")
    assert "notes.txt" in row["files"]
    assert row["runner_kind"] == "generic"


def test_docs_only_repo_builds(tmp_path):
    work = _work(tmp_path, {"docs/deploy.md": "port 8010\n",
                            "docker-compose.yml": "services:\n  web:\n    image: x\n"})
    row = _generic(work, "Tidy the deployment notes")
    assert "docs/deploy.md" in row["files"]
    assert row["runner_kind"] == "generic"
