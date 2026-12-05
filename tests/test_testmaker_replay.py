"""Replay archived TESTMAKER reports without invoking the author or tests."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

_SCRIPT = Path(__file__).resolve().parent / "tools" / "testmaker_replay_check.py"


@pytest.mark.parametrize("provenance", ["probe", "qualified_junit", "unknown"])
def test_replay_kept_counts_with_archived_attempts(tmp_path, provenance):
    out = tmp_path / "out"
    job = out / "sample"
    job.mkdir(parents=True)
    tree = tmp_path / "product"
    tree.mkdir()
    (tree / "subject.py").write_text(
        "class MissingEntry(Exception):\n    pass\n"
        "class Device:\n    def __init__(self, number):\n        self.number = number\n"
        "def lookup(key):\n    raise MissingEntry(key)\n"
        "def observe():\n    return 1\n",
        encoding="utf-8",
    )
    issue = tmp_path / "issue.md"
    clause = "Return an observable value."
    issue.write_text(f"# Public request\n\n7. {clause}\n", encoding="utf-8")
    jobs = tmp_path / "jobs.tsv"
    jobs.write_text(
        "job_id\ttree\tissue\tclause\tseed\nsample\tproduct\tissue.md\tc7\t1\n",
        encoding="utf-8",
    )
    (job / "grounding.json").write_text(
        json.dumps({"clause": clause, "runs": {"a": [2, 3]}}),
        encoding="utf-8",
    )
    module = job / "test_saved.py"
    module.write_text(
        "from subject import Device, lookup, observe\n"
        "def test_o1_lookup():\n    lookup('missing-key')\n"
        "def test_o2_device():\n    Device()\n"
        "def test_o3_observe():\n    assert observe() == 2\n",
        encoding="utf-8",
    )
    cases = {
        "test_o1_lookup": "MissingEntry",
        "test_o2_device": "TypeError",
        "test_o3_observe": "AssertionError",
    }
    with (out / "tests_lenient.tsv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream, delimiter="\t")
        table.writerow(
            [
                "job_id",
                "tree_name",
                "clause",
                "gen",
                "test",
                "verdict",
                "kept",
                "test_file",
            ]
        )
        for name in cases:
            table.writerow(
                [
                    job.name,
                    tree.name,
                    "c7",
                    "a",
                    name,
                    "RED",
                    "Y",
                    f"{job.name}/{module.name}",
                ]
            )
    for number in (1, 2, 3):
        attempt = job / "a" / "runs" / f"{number:02}"
        attempt.mkdir(parents=True)
        junit = ElementTree.Element("testsuite")
        if number > 1:
            for name, error in cases.items():
                case = ElementTree.SubElement(
                    junit, "testcase", name=name, classname=module.stem
                )
                fail = ElementTree.SubElement(
                    case, "failure", message=f"{error}: example"
                )
                if name == "test_o1_lookup" and provenance == "qualified_junit":
                    fail.text = (
                        "test_saved.py:3:\nE   subject.MissingEntry: missing-key"
                    )
        ElementTree.ElementTree(junit).write(attempt / "junit.xml", encoding="utf-8")
        (attempt / "outcomes.json").write_text(
            json.dumps({"exit_code": 1 if number > 1 else 2, "complete": number > 1}),
            encoding="utf-8",
        )
        if provenance == "probe":
            phases = [
                {
                    "nodeid": f"tests/{module.name}::test_o1_lookup",
                    "phase": "call",
                    "outcome": "failed",
                    "failure_line": 3,
                    "failure_column": 4,
                    "exception_origin": ["subject.py", "MissingEntry"],
                }
            ]
            (attempt / "pytest.json").write_text(
                json.dumps({"phases": phases}), encoding="utf-8"
            )
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(out), "--jobs", str(jobs)],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    expected = (
        "sample\t3\t0\t1\t2\t2\t0"
        if provenance == "unknown"
        else "sample\t3\t1\t1\t1\t1\t0"
    )
    assert result.stdout.splitlines()[1:] == [expected]
