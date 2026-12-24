"""Resume refuses moved, damaged or outdated run records, says why, and writes nothing."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from _resume_fixture import lock_held_elsewhere, stopped_run, tree

from stateframe import resume


def _journal(run: Path, *lines: str) -> None:
    folder = run / "worker" / "measurement-runs" / "measured"
    folder.mkdir(parents=True)
    (folder / "events.jsonl").write_text("\n".join(lines))


def _record(sequence: int, previous: str | None) -> str:
    return json.dumps({"sequence": sequence, "previous_hash": previous, "record_hash": f"h{sequence}"})


def _moved(run: Path) -> Path:
    moved = run.with_name("elsewhere")
    shutil.move(run, moved)
    return moved


def _without_start_snapshot(run: Path) -> Path:
    shutil.rmtree(run / "parent")
    return run


def _unreadable_journal_line(run: Path) -> Path:
    _journal(run, _record(1, None), "{broken", _record(2, "h1"), "")
    return run


def _broken_journal_chain(run: Path) -> Path:
    _journal(run, _record(1, None), _record(2, "not-h1"), "")
    return run


def _older_spec(run: Path) -> Path:
    spec = json.loads((run / "spec.json").read_text())
    del spec["environment"]
    (run / "spec.json").write_text(json.dumps(spec))
    return run


def _other_schema(run: Path) -> Path:
    spec = json.loads((run / "spec.json").read_text())
    (run / "spec.json").write_text(json.dumps({**spec, "schema": "stateframe-run/0"}))
    return run


@pytest.mark.parametrize("damage,refusal", [
    (_moved, "this run directory was moved"),
    (_without_start_snapshot, "the run's start snapshot parent/ is missing"),
    (_unreadable_journal_line, "the engine journal is damaged (journal record 2 is not valid JSON)"),
    (_broken_journal_chain, "the engine journal is damaged (journal lineage broken at record 2)"),
    (_older_spec, "spec.json lacks 'environment'; this run was made by an older stateframe"),
    (_other_schema, "spec.json is not a stateframe-run/1 run spec"),
], ids=["moved", "no-parent", "bad-journal-line", "broken-chain", "older-spec", "other-schema"])
def test_damaged_records_are_refused_and_left_untouched(tmp_path, damage, refusal):
    run = damage(stopped_run(tmp_path))
    before = tree(tmp_path)
    with pytest.raises(resume.ResumeRefused) as refused:
        resume.assess(run)
    assert refusal in str(refused.value)
    assert tree(tmp_path) == before


def test_a_directory_another_stateframe_process_uses_is_refused(tmp_path):
    run = stopped_run(tmp_path)
    with lock_held_elsewhere(run / resume.RUN_LOCK):
        before = tree(run)
        with pytest.raises(resume.ResumeRefused, match="in use by another stateframe process"):
            resume.assess(run)
        assert tree(run) == before


def test_an_intact_record_with_a_torn_last_journal_line_is_accepted(tmp_path):
    # The control for the table above: a hard kill mid-append must not count as damage.
    run = stopped_run(tmp_path)
    _journal(run, _record(1, None), _record(2, "h1"), '{"sequence": 3, "prev')
    assert resume.assess(run)["run"] == run
