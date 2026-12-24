"""A reviewer who reads only the run's output learns which changes final.diff leaves out."""
from __future__ import annotations

from pathlib import Path

from test_final_diff_secret_export import _pin_home, _run_with_home

from stateframe import cli, runner, workcopy

PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def _summary(run: Path, changed: list[str]) -> dict[str, object]:
    """Only the fields the printed summary cannot do without."""
    return {"run_dir": str(run), "succeeded": True, "files_changed": changed,
            "tests_before": {"passed": False, "command": "pytest"}, "tests_after": {"command": "pytest"}, "check_outcome": "pass",
            "runtime_outcome": "completed", "artifact": "saved"}


def test_the_printed_result_names_omitted_binary_files_and_keeps_line_endings(tmp_path, monkeypatch, capsys):
    home, identity = _pin_home(tmp_path, monkeypatch)
    repo, run = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    (repo / "logo.png").write_bytes(PNG)
    (repo / "notes.txt").write_bytes(b"one\r\ntwo\r\n")
    work = workcopy.create(repo, run / "workspace")
    (work.copy / "logo.png").write_bytes(PNG + b"\x00new")
    (work.copy / "notes.txt").write_bytes(b"one\r\n2\r\n")
    _run_with_home(run, repo, home, identity)
    assert runner._export_final_diff(work, run, identity) is None  # the product writes final.diff

    diff = (run / "final.diff").read_bytes()
    assert b"binary/line-ending change: logo.png (text diff omitted; byte-level change recorded).\n" in diff
    assert b"-two\r\n+2\r\n" in diff  # CRLF text is not omitted and keeps its bytes

    cli._print_summary(_summary(run, sorted(workcopy.changed_files(work))))
    printed = capsys.readouterr().out
    assert "binary/line-ending change: logo.png (text diff omitted" in printed
    rows = dict(line.strip().split(": ", 1) for line in printed.splitlines() if ": " in line)
    assert "logo.png" in rows["files changed"]
    assert rows["run directory"] == str(run)  # the changed bytes are in workspace/ under this directory
