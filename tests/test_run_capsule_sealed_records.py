"""A stopped run carries the same saved work into a new run whether or not its records were compacted."""
from __future__ import annotations

import hashlib
import json
import sys

import enginecheck
import pytest
import test_resume_keeps_saved_work as stopped
from _journal import journal_bytes, measurement_journal_paths, write_journal_bytes
from enginecheck.resume import _document, _engine_arguments, interrupt_in_flight

from stateframe import run_capsule, runner
from stateframe.engine import kernel_measurement
from stateframe.engine.kernel_measurement import canonical_bytes

pytestmark = pytest.mark.host_sandbox

# The command line as usual, but the stopped run keeps its loose records.
LOOSE = ("import runpy, sys; from stateframe import runner; "
         "runner.finish_run_storage = lambda *a, **k: {'checkpoints': None, 'env': None}; "
         "sys.argv = ['stateframe', *sys.argv[1:]]; runpy.run_module('stateframe', run_name='__main__')")


def _state(run):
    spec = run_capsule.read_spec(run)
    capsule = run_capsule.derive(run, spec)
    return (capsule.files, capsule.turns_used, capsule.max_turns, capsule.session_context, capsule.unfinished,
            capsule.unreadable, capsule.kept_deletions, capsule.timing, capsule.failed_checks, capsule.encoded(),
            list(run_capsule._journal_rows(run)), run_capsule.saved_step(run, spec))


@pytest.mark.parametrize("large_records", [False, True], ids=["inline", "blobs"])
def test_compacting_a_stopped_run_does_not_change_what_is_continued(tmp_path, monkeypatch, large_records):
    scenario = enginecheck.Scenario(files=stopped.FILES, task="Fix add and mul in pkg/core.py so the tests pass.",
                                    steps=[stopped.FIRST, stopped.READ, stopped.SECOND], max_turns=6)
    repo, run = tmp_path / "repo", tmp_path / "run"
    enginecheck._write_repo(repo, scenario.files)
    arguments = list(_engine_arguments(scenario, repo, run, "{endpoint}"))
    at = arguments.index("-m")
    assert arguments[at + 1] == "stateframe" and arguments[0] == sys.executable
    arguments[at:at + 2] = ["-c", LOOSE]
    interrupt_in_flight(arguments, enginecheck._engine_environment(scenario.switches), run,
                        _document(scenario.steps), stop_after=2)
    [journal] = measurement_journal_paths(run)
    if large_records:  # the engine moves a large closing record out of the journal line
        lines = journal_bytes(journal).decode().splitlines()
        moved = 0
        for index, line in enumerate(lines):
            row = json.loads(line)
            if row.get("kind") == "action_outcome_closed" and "$blob" not in row["record"]:
                data = canonical_bytes(row["record"])
                name = hashlib.sha256(data).hexdigest()
                kernel_measurement._ensure_journal_blob_directory(journal)
                kernel_measurement._write_journal_blob(journal, name, data, data, None)
                row["record"] = {"$blob": name, "bytes": len(data)}
                lines[index] = json.dumps(row)
                moved += 1
        assert moved
        # A check StateFrame wrote itself was failing when the run stopped.
        lines += [json.dumps(row) for row in (
            {"kind": "blind_witness_authored", "id": "O1", "sha256": "a" * 64, "requirement": "mul multiplies"},
            {"kind": "witness_executed", "obligation_id": "O1", "node_id": "tests/_witness/O1.py::test_mul",
             "product": "b" * 64, "outcome": "product_red", "observation": "assert 5 == 6"})]
        write_journal_bytes(journal, ("\n".join(lines) + "\n").encode())
        monkeypatch.setattr(run_capsule.resume_module, "_journal_lineage_ok", lambda root: None)
    loose = _state(run)
    assert loose[0]["pkg/core.py"].startswith(b"def add(a, b):\n    return a + b")
    assert [check["failure"] for check in loose[8].get("checks", [])] == (["assert 5 == 6"] if large_records else [])

    runner.finish_run_storage(run, printer=lambda line: pytest.fail(line))

    assert not journal.exists() and journal.with_name("events.jsonl.xz").is_file()
    assert _state(run) == loose
