"""Cross-check: anything the frame may show the model must exist in the run copy.

public_path (what may be shown) and the workcopy Admission (what is copied) answer
different questions. Admission is the wider set, so the invariant is one-way:
public_path(rel) == rel  =>  Admission.admitted(rel).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kernel_public_localization import public_path

workcopy_ignore = pytest.importorskip("stateframe.workcopy_ignore")

NAMES = ("reports", "build", "dist", "coverage", "target", "private", "grader", "hidden")
PATHS = (
    [f"{name}/x.py" for name in NAMES]
    + [f"pkg/{name}/x.py" for name in NAMES]
    + ["pkg/mod.py", "src/pkg/sub/mod.py", ".github/ci.yml", ".git/config", "tests/test_a.py"]
)


@pytest.fixture()
def admission(tmp_path: Path):
    for rel in PATHS:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
    return workcopy_ignore.Admission.for_root(tmp_path, use_git=False)


@pytest.mark.parametrize("rel", PATHS)
def test_shown_path_is_copied(admission, rel):
    if public_path(rel) == rel:
        assert admission.admitted(rel), f"{rel} may be shown but is not in the run copy"


@pytest.mark.parametrize("name", ("reports", "build", "dist", "coverage", "target"))
def test_output_names_agree_nested_shown_and_copied(admission, name):
    nested = f"pkg/{name}/x.py"
    assert public_path(nested) == nested
    assert admission.admitted(nested)
