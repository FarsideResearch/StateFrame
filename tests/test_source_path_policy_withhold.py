"""Path policy: build/output names are private only at top level; bad selected paths are withheld."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_frame_source_snapshot import FrameAllocationReplanNeeded, frame_source_snapshot
from kernel_public_localization import public_path
from kernel_request_evidence_closure import source_revision
from stateframe.workcopy import frame_source_path_allowed

BODY = "".join(f"def f{i}():\n    return {i}\n" for i in range(5))


class _Journal:
    def __init__(self) -> None:
        self.rows: list[tuple[str, dict[str, object]]] = []

    def emit(self, kind: str, **fields: object) -> None:
        self.rows.append((kind, fields))


def _setup(tmp_path: Path, paths: list[str]):
    root = tmp_path / "repo"
    plan: dict[str, object] = {"units": [], "source_contents": {}, "revisions": {},
                               "deferred_paths": []}
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(BODY, encoding="utf-8")
        plan["units"].append({"path": path, "start_line": 1, "end_line": 4})
        plan["source_contents"][path] = BODY
        plan["revisions"][path] = source_revision(BODY)
    journal = _Journal()
    runtime = SimpleNamespace(owner=SimpleNamespace(root=root), _empirical_frame_sources={},
                              journal=journal)
    return runtime, plan, journal


@pytest.mark.parametrize("path", ["pkg/reports/x.py", "a/b/coverage/z.py"])
def test_nested_output_named_dirs_are_public_and_seal(tmp_path, path):
    assert public_path(path) == path
    runtime, plan, journal = _setup(tmp_path, [path])
    sources = frame_source_snapshot(runtime, plan)
    assert sources[path] == BODY
    assert [u["path"] for u in plan["units"]] == [path]
    assert not journal.rows


@pytest.mark.parametrize("path", ["pkg/build/y.py", "pkg/dist/q.py"])
def test_nested_build_names_pass_public_path_but_copier_keeps_them_out(tmp_path, path):
    """public_path no longer rejects them; the copy's own ignore list still does, so they are withheld."""
    assert public_path(path) == path and not frame_source_path_allowed(path)
    runtime, plan, journal = _setup(tmp_path, [path, "pkg/ok.py"])
    sources = frame_source_snapshot(runtime, plan)
    assert path not in sources and "pkg/ok.py" in sources
    assert [(r[1]["path"], r[1]["rule"]) for r in journal.rows] == [(path, "copier_disallowed")]


@pytest.mark.parametrize("path", ["dist/z.py", "reports/a.py", "build/b.py", "coverage/c.py"])
def test_top_level_output_dirs_stay_private_and_are_withheld(tmp_path, path):
    assert public_path(path) is None
    runtime, plan, journal = _setup(tmp_path, [path, "pkg/ok.py"])
    sources = frame_source_snapshot(runtime, plan)
    assert path not in sources and sources["pkg/ok.py"] == BODY
    assert [u["path"] for u in plan["units"]] == ["pkg/ok.py"]
    assert journal.rows == [("source_unit_withheld", {
        "producer": "kernel_frame_source_snapshot", "path": path, "rule": "not_public",
        "request_id": None, "dispatch": False})]
    # Second preparation on the same plan neither raises nor re-journals.
    frame_source_snapshot(runtime, plan)
    assert len(journal.rows) == 1


@pytest.mark.parametrize("path", ["pkg/private/a.py", "grader/x.py", "tests/hidden/t.py",
                                  "pkg/gold/g.py", "pkg/node_modules/m.py", "pkg/backups/b.py"])
def test_secret_names_private_at_any_depth_and_not_fatal(tmp_path, path):
    assert public_path(path) is None
    runtime, plan, journal = _setup(tmp_path, [path, "pkg/ok.py"])
    sources = frame_source_snapshot(runtime, plan)
    assert path not in sources and "pkg/ok.py" in sources
    assert [r[1]["path"] for r in journal.rows] == [path]


def test_git_path_withheld_not_fatal(tmp_path):
    runtime, plan, journal = _setup(tmp_path, ["pkg/ok.py", ".git/x.py"])
    frame_source_snapshot(runtime, plan)
    assert [r[1]["path"] for r in journal.rows] == [".git/x.py"]


def test_unit_visibility_withheld_path_still_replans(tmp_path):
    # Unit visibility is not path policy: a fresh selection under the current
    # unit can drop the path, so this stays a replan and journals nothing.
    runtime, plan, journal = _setup(tmp_path, ["pkg/ok.py", "pkg/secret.py"])
    runtime._unit_policy = SimpleNamespace(visible=lambda path: path != "pkg/secret.py")
    with pytest.raises(FrameAllocationReplanNeeded, match="withheld path"):
        frame_source_snapshot(runtime, plan)
    assert journal.rows == []


@pytest.mark.parametrize("path", [
    "pkg/reports/x.py", "pkg/build/y.py", "dist/z.py", "reports/r.py", "pkg/private/a.py",
    "grader/g.py", "tests/hidden/t.py", ".git/config", "a/__pycache__/m.py", "pkg/ok.py",
    "../escape.py", "/abs.py", "pkg//dup.py",
])
def test_invariant_visible_means_public_or_withheld_never_replan(tmp_path, path):
    runtime, plan, journal = _setup(tmp_path, ["pkg/anchor.py"])
    if not path.startswith("/") and ".." not in path:
        target = runtime.owner.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(BODY, encoding="utf-8")
        plan["revisions"][path] = source_revision(BODY)
    plan["units"].append({"path": path, "start_line": 1, "end_line": 2})
    try:
        sources = frame_source_snapshot(runtime, plan)
    except FrameAllocationReplanNeeded as failure:  # pragma: no cover - the bug
        pytest.fail(f"path policy raised a replan for {path}: {failure}")
    if path in sources:
        assert public_path(path) == path and frame_source_path_allowed(path)
    else:
        assert any(r[1]["path"] == path for r in journal.rows)


def test_repeated_preparations_with_withheld_path_never_exhaust(tmp_path):
    """The old loop replanned on a bad path name, saw the same revision set, and refused."""
    runtime, plan, _journal = _setup(tmp_path, ["dist/z.py", "pkg/ok.py"])
    for _ in range(3):
        sources = frame_source_snapshot(runtime, copy.deepcopy(plan))
        assert set(sources) == {"pkg/ok.py"}
