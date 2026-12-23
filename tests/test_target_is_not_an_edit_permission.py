"""--target chooses what a request shows. It never declares a file as an output the run may edit."""

from __future__ import annotations

import hashlib

import pytest
from kernel_required_tests import _declared_product_paths

from stateframe.task_row import build_row
from stateframe.workcopy import WorkCopy

FILES = {
    "input/tickets.csv": "id,status\n1,open\n",
    "report.py": "TOTAL = 0\n",
    "tests/test_report.py": "def test_report():\n    assert True\n",
}


@pytest.mark.parametrize("options", [
    pytest.param({"checks": ["tests/test_report.py"]}, id="pytest"),
    pytest.param({"checks": None, "runner_kind": "generic", "test_command": ("true",)}, id="own-command"),
])
def test_target_reaches_the_request_without_declaring_an_output(tmp_path, options):
    baseline = {}
    for path, text in FILES.items():
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(text)
        baseline[path] = hashlib.sha256(text.encode()).hexdigest()
    row = build_row(WorkCopy(tmp_path, tmp_path, baseline), task="Build the weekly report.",
                    target="input/tickets.csv", **options)

    assert row["named_target_path"] == "input/tickets.csv"
    without = {key: value for key, value in row.items() if key != "named_target_path"}
    assert "target_path" not in row
    assert _declared_product_paths(row) == _declared_product_paths({**without, "files": row["files"]})
    renamed = {**without, "target_path": row["named_target_path"], "files": {}}
    assert "input/tickets.csv" in _declared_product_paths(renamed)
    assert "input/tickets.csv" not in _declared_product_paths({**row, "files": {}})
