"""The read ledger admits an exact edit of a changed file only when its old text is unique there."""
from __future__ import annotations

import pytest
from kernel_edit_rejection_fresh_text import annotate_rejection
from kernel_model_read_revisions import ModelReadRevisionLedger, revision_of
from probes.react_repair import replace_fn, str_replace_edit

READ = b"first = 1\nvalue = 2\nlast = 3\n"


@pytest.fixture(autouse=True)
def _shipped_text_edits(monkeypatch):
    monkeypatch.setenv("STATEFRAME_TOKENLAB_NONPY_EDITS", "on")


@pytest.fixture
def changed(tmp_path):
    """Write a file the model read as READ and that now holds other bytes."""
    def make(current: bytes, name: str = "app.py"):
        path = tmp_path / name
        path.write_bytes(current)
        return path, ModelReadRevisionLedger({name: revision_of(READ)})
    return make


def _edit(path, ledger, old, new):
    return str_replace_edit(path, old, new, root=path.parent, model_read_revisions=ledger)


@pytest.mark.parametrize("name, current, old, new, expected", [
    ("app.py", b"# new\n" + READ, "value = 2", "value = 5", b"# new\nfirst = 1\nvalue = 5\nlast = 3\n"),
    ("notes.txt", b"\xff\n" + READ, "value = 2", "value = 5", b"\xff\nfirst = 1\nvalue = 5\nlast = 3\n"),
    ("notes.txt", READ.replace(b"\n", b"\r\n"), "value = 2", "value = 5",
     b"first = 1\r\nvalue = 5\r\nlast = 3\r\n"),
    ("app.py", b"# caf\xc3\xa9\n" + READ, "value = 2\n", "", b"# caf\xc3\xa9\nfirst = 1\nlast = 3\n"),
])
def test_unique_old_text_is_replaced_in_the_current_file(changed, name, current, old, new, expected):
    path, ledger = changed(current, name)
    assert _edit(path, ledger, old, new).startswith("str_replace applied.")
    assert path.read_bytes() == expected
    note = ledger.applied_note(path.parent, path, expected)
    assert note.startswith(f"{name} had changed since your last read.")
    assert "last = 3" in note


def test_the_ledger_keeps_the_old_revision_until_the_model_reads_again(changed):
    path, ledger = changed(b"# new\n" + READ)
    before = ledger.snapshot()
    assert _edit(path, ledger, "value = 2", "value = 5").startswith("str_replace applied.")
    ledger.observe_applied(path.parent, path, path.read_bytes())
    assert ledger.snapshot() == before
    refusal = replace_fn(path, "missing", "def missing():\n    pass\n", root=path.parent,
                         model_read_revisions=ledger)
    assert "changed since your last read" in refusal
    ledger.observe_read(path.parent, path, revision_of(path.read_bytes()))
    assert _edit(path, ledger, "value = 5", "value = 6").startswith("str_replace applied.")
    assert ledger.applied_note(path.parent, path, path.read_bytes()) == ""
    ledger.observe_applied(path.parent, path, path.read_bytes())
    assert ledger.snapshot() == {"app.py": revision_of(path.read_bytes())}


def test_a_rejected_edit_leaves_no_note_for_the_next_one(changed):
    path, ledger = changed(b"# new\n" + READ)
    assert "REJECTED" in _edit(path, ledger, "value = 2", "value = (")
    ledger.observe_read(path.parent, path, revision_of(path.read_bytes()))
    assert _edit(path, ledger, "value = 2", "value = 5").startswith("str_replace applied.")
    assert ledger.applied_note(path.parent, path, path.read_bytes()) == ""


@pytest.mark.parametrize("current, old, reason", [
    (READ.replace(b"value = 2", b"value = 9"), "value = 2", "old_str not found"),
    (READ + READ, "value = 2", "old_str matches 2 places"),
    # An almost equal line must not be edited: only the exact text counts on a changed file.
    (READ.replace(b"value", b"    value"), "\tvalue = 2", "old_str not found"),
])
def test_other_old_text_is_refused_with_the_current_text(changed, current, old, reason, monkeypatch):
    monkeypatch.setenv("STATEFRAME_EMPIRICAL_FIXES", "on")
    path, ledger = changed(current, "notes.txt")
    refusal = _edit(path, ledger, old, "value = 5")
    assert "notes.txt changed since your last read" in refusal and reason in refusal
    assert path.read_bytes() == current
    shown = annotate_rejection(refusal, root=path.parent, path="notes.txt", old_text=old)
    assert shown.startswith(refusal)
    assert "first = 1" in shown and "last = 3" in shown


def test_an_ambiguous_edit_of_an_unchanged_file_keeps_its_short_reply(changed):
    path, _ = changed(READ + READ, "notes.txt")
    reply = _edit(path, ModelReadRevisionLedger(), "value = 2", "value = 5")
    assert annotate_rejection(reply, root=path.parent, path="notes.txt", old_text="value = 2") == reply


def test_a_deleted_file_is_reported_missing_and_not_as_changed(changed):
    path, ledger = changed(READ)
    path.unlink()
    reply = _edit(path, ledger, "value = 2", "value = 5")
    assert "does not exist" in reply or "missing" in reply
    assert ledger.exact_edit_refusal(path.parent, path, operation="str_replace", old_text="x") is None


def test_the_edited_place_is_limited_in_size(changed):
    path, ledger = changed(b"# new\n" + READ, "notes.txt")
    new = "\n".join(f"line {number}" for number in range(500))
    assert _edit(path, ledger, "value = 2", new).startswith("str_replace applied.")
    note = ledger.applied_note(path.parent, path, path.read_bytes())
    assert "(cut short)" in note and "line 0\n" in note and "line 499" not in note
    path, ledger = changed(b"# new\n" + READ, "wide.txt")
    _edit(path, ledger, "value = 2", "x" * 100_000)
    assert len(ledger.applied_note(path.parent, path, path.read_bytes())) < 5000
