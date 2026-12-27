"""Create real public row metadata for the small joined-command fixtures."""

from pathlib import Path
from shutil import copytree

from kernel_information_policy import InformationPolicy
from stateframe.task_row import build_row
from stateframe.workcopy import create

CHECK = "tests/test_joined_capture_fixture.py"


def production_joined_row(parent: Path, brief: str, *, edit_paths=None) -> dict[str, object]:
    """Use the actual task builder without adding files to the tested snapshots."""
    source = parent.with_name("row-source")
    copytree(parent, source)
    check = source / CHECK
    check.parent.mkdir(parents=True, exist_ok=True)
    with check.open("x", encoding="utf-8") as stream:
        stream.write("def test_joined_capture_fixture():\n    assert True\n")
    work = create(source, parent.with_name("row-work"))
    row = build_row(work, task=brief, checks=[CHECK], edit_paths=edit_paths)
    row["_bridge_ordinary_brief"] = brief
    row["information_policy"] = {
        "information_policy_version": "information-policy/1",
        "initial_oracle_symptom": "OFF",
        "live_grader_feedback": "FINAL_ONLY",
        "target_disclosure": "PUBLIC_PATHS_UNLOCALIZED",
    }
    projected = InformationPolicy(row).worker_row(row)
    assert projected["tier"] == "USER-REPO"
    assert projected["scoped_edits"] is row["scoped_edits"]
    assert projected["allowed_product_paths"] == row["allowed_product_paths"]
    return projected
