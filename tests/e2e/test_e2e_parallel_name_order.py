"""Subframes run in projects where one name continues the name of a folder beside it."""
from __future__ import annotations

from pathlib import Path

import pytest

from barrier_endpoint import BarrierEndpoint
from e2e_support import read_json, run_cli, subframe_directories, tool_step
from test_e2e_parallel_controls import _call_result, _contract, _parallel, _simple_repo

pytestmark = pytest.mark.host_sandbox

# ".", "-" and " " sort before "/", so comparing folder by folder gives another order than comparing text.
LAYOUTS = {
    "plain": (),
    "module-beside-package": ("pkg.py",),
    "folder-with-suffix": ("pkg-tests/unit/check_values.py", "tests-extra/data.txt"),
    "nested": ("src/app/main.py", "src/app.py", "src/app/sub/x.py", "src/app/sub-old/x.py"),
    "space": ("pkg notes/read me.txt", "pkg notes.txt"),
    "non-ascii": ("pkgé/größe.py", "pkg.日本/data.txt", "é/a.py", "é.py"),
}


@pytest.mark.parametrize("names", LAYOUTS.values(), ids=LAYOUTS)
def test_subframes_run_beside_names_that_continue_a_folder_name(
        tmp_path: Path, isolated_engine_python: Path, names: tuple[str, ...]) -> None:
    repo = _simple_repo(tmp_path / "repo")
    (repo / "pkg/a.py").write_text("VALUE = 1\n")
    (repo / "pkg/b.py").write_text("OTHER = 1\n")
    (repo / "tests/test_a.py").write_text("from pkg.a import VALUE\n\ndef test_value():\n    assert VALUE == 2\n")
    for name in names:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(f"# {name}\n", encoding="utf-8")
    parent = [
        _parallel(_contract("a", "Set the tested value to two.", owns=["pkg/a.py"], checks=["tests/test_a.py"]),
                  _contract("b", "Update the independent value.", owns=["pkg/b.py"])),
        tool_step("done", {"summary": "Both subframes finished."}),
    ]
    children = {
        "a": [tool_step("str_replace", {"path": "pkg/a.py", "old_str": "VALUE = 1", "new_str": "VALUE = 2"})],
        "b": [tool_step("str_replace", {"path": "pkg/b.py", "old_str": "OTHER = 1", "new_str": "OTHER = 2"}),
              tool_step("done", {"summary": "The independent edit is complete."})],
    }
    run_dir = tmp_path / "run"
    with BarrierEndpoint(parent, children) as endpoint:
        completed = run_cli(isolated_engine_python, endpoint.url, repo, run_dir,
                            "Set the tested value to two and update the independent value.", parallel="2")
    problems = run_dir / "problems.jsonl"
    told = problems.read_text(encoding="utf-8")[:1500] if problems.is_file() else completed.stderr[-1500:]
    assert set(subframe_directories(run_dir)) == {"a", "b"}, told
    assert {item.unit_id: item.status for item in _call_result(run_dir).outcomes} == {
        "a": "COMMITTED", "b": "COMMITTED_UNVERIFIED"}, told  # b has no check of its own
    summary = read_json(run_dir / "summary.json")
    assert (completed.returncode, summary["files_changed"]) == (0, ["pkg/a.py", "pkg/b.py"]), told
    endpoint.assert_consumed()
