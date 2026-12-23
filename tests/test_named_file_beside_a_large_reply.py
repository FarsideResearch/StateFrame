"""A small file the user named stays whole while a large reply is being cut, and later on."""
from __future__ import annotations

import pytest
from test_scoped_required import _exception_world, _kinds, _slot, _snapshot
from test_task_text_first import _module, _run, _text

from stateframe.workcopy import create
from _separate_runs import separate_runs  # noqa: F401

ANSWER = "def answer():\n    return 1\n"
OTHER = "def other():\n    return 7\n"
TASK = "Fix `answer` in app/answer.py so it returns 2."
DONE = {"tool": "done", "arguments": {}}


def _project(tmp_path, *, table: str, modules: int = 0):
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "data").mkdir()
    (repo / "tests").mkdir()
    for path, text in {
        "app/__init__.py": "", "app/answer.py": ANSWER, "app/other.py": OTHER, "data/table.txt": table,
        "tests/test_answer.py": "from app.answer import answer\n\n\ndef test_answer():\n    assert answer() == 2\n",
        **{f"app/mod{index:03d}.py": _module(index, 12_000) for index in range(modules)},
    }.items():
        (repo / path).write_text(text, encoding="utf-8")
    return create(repo, tmp_path / "copy")


ROWS = "".join(f"row {number:05d} " + "value " * 12 + "\n" for number in range(4_000))
LONG_LINE = "\n" + "x" * 70_850 + "\n"
READ = {"tool": "read", "arguments": {"path": "data/table.txt"}}
SMALL = {"tool": "grep", "arguments": {"pattern": "NOT_THERE", "path": "app"}}
REPLIES = {
    "page of rows": (ROWS, READ),
    "one long line": (LONG_LINE, READ),
    "search": (ROWS, {"tool": "grep", "arguments": {"pattern": "row", "path": "data"}}),
}


@pytest.mark.parametrize("context", [65_536, 262_144])
@pytest.mark.parametrize("tokenize", [False, True], ids=["estimated", "counted"])
@pytest.mark.parametrize("reply", REPLIES)
@pytest.mark.parametrize(("task", "named"), [
    (TASK, [ANSWER]), (TASK + " Keep app/other.py as it is.", [ANSWER, OTHER])], ids=["one file", "two files"])
def test_named_files_are_whole_in_every_request(tmp_path, monkeypatch, reply, tokenize, context, task, named):
    table, step = REPLIES[reply]
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _project(tmp_path, table=table), task, context=context, tokenize=tokenize,
        turns=3, steps=[step, SMALL, DONE])

    assert len(requests) == 3 and not _kinds(events, "working_set_blocked")
    missing = [[text for text in named if text not in _text(request)] for request in requests]
    assert missing == [[], [], []]
    shown = _text(requests[1])
    assert "x" * 2_000 in shown if reply == "one long line" else shown.count("row 0") >= 20


@pytest.mark.parametrize("tokenize", [False, True], ids=["estimated", "counted"])
def test_a_large_file_the_task_names_is_readable(tmp_path, monkeypatch, tokenize):
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _project(tmp_path, table=ROWS), TASK + " The rows are in data/table.txt.",
        context=65_536, tokenize=tokenize, turns=2, steps=[READ, DONE])
    assert len(requests) == 2 and not _kinds(events, "working_set_blocked")
    assert ANSWER in _text(requests[1]) and _text(requests[1]).count("row 0") >= 20


def test_files_a_large_page_pushed_out_come_back(tmp_path, monkeypatch):
    _outcome, _events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _project(tmp_path, table=ROWS, modules=6), TASK, context=65_536, turns=3,
        steps=[READ, SMALL, DONE])
    shown = [[index for index in range(6) if _module(index, 12_000) in _text(request)] for request in requests]
    print("SHOWN", shown, [len(_text(request)) for request in requests])
    assert len(shown) == 3 and len(shown[1]) < len(shown[0]) <= len(shown[2]) + 1


def test_named_files_are_the_target_then_the_paths_in_the_task():
    from kernel_scoped_required import named_files

    paths = ["app/a.py", "app/b.py", "lib/b.py", "config.py"]
    assert named_files(paths, "See `app/b.py`, then a.py and ./lib/b.py.", "config.py") == (
        "config.py", "app/b.py", "app/a.py", "lib/b.py")
    # One name for two files, a module name in prose and a path that is not there name nothing.
    assert named_files(paths, "Fix b.py and the config; see old/config.py.x") == ()


@pytest.mark.parametrize(("size", "kept", "fits"), [
    (6, 500, True), (300, 3, True), (300, 0, False), (450, 450, True), (450, 449, False)])
@pytest.mark.parametrize("named", [True, False])
def test_only_a_named_file_shortens_a_reply_when_it_is_small_or_the_reply_outweighs_it(size, kept, fits, named):
    from kernel_scoped_required import narrow

    _snap, runtime, capture = _exception_world()
    snap = _snapshot([_slot("pkg/core.py", "x = 1\n" * (size // 6), 1)], byte_cap=3_000)
    if named:
        runtime._scoped_required_named = ("pkg/core.py",)

    def trial(candidate):
        left = kept if candidate.sources else 600
        return "ok", [{"slot_id": "message:7", "kind": "message", "role": "tool",
                       "original_bytes": 900, "retained_bytes": left}], ()

    narrowed, _ = narrow(runtime, capture, snap, snap, trial,
                         is_blocked=lambda value: value == "blocked", task_text="")
    whole = [slot.identity.path for slot in narrowed.sources]
    assert whole == (["pkg/core.py"] if fits and named else [])


@pytest.mark.parametrize(("lost_without_files", "files"), [(0, ["pkg/core.py"]), (6_000, ["pkg/core.py"])])
def test_the_reply_gives_way_before_a_small_named_file_or_a_loaded_skill(lost_without_files, files):
    from kernel_scoped_required import narrow
    from kernel_working_set_omission import RequestLoss

    _snap, runtime, capture = _exception_world()
    runtime._scoped_required_named = ("pkg/core.py",)
    snap = _snapshot([_slot("pkg/core.py", "x = 1\n" * 40, 1)], byte_cap=3_000)
    asked = []

    def trial(candidate):
        asked.append((bool(candidate.sources), candidate.skills_first))
        skill_lost = lost_without_files or (6_000 if candidate.sources and not candidate.skills_first else 0)
        cut = 240 if candidate.sources and not skill_lost else 0
        return "ok", RequestLoss(False, cut, 0, 0, 500 if cut else 0, skill_lost), ()

    narrowed, outcome = narrow(runtime, capture, snap, snap, trial, loss_of=lambda _snapshot, loss: loss,
                               is_blocked=lambda value: value == "blocked", task_text="")

    assert [slot.identity.path for slot in narrowed.sources] == files and not narrowed.skills_first
    # A skill that is lost even without a file is not this file's cost, so nothing is tried again.
    assert outcome[1].held_bytes == lost_without_files
    assert ((True, True) in asked) is (not lost_without_files)


def test_a_larger_named_file_never_uses_up_the_room_of_the_small_ones():
    from kernel_scoped_required import narrow, small_files

    sizes = {"pkg/a.py": 2_014, "pkg/big.py": 8_503, "pkg/c.py": 1_509, "pkg/d.py": 2_406}
    assert small_files(sizes, {"tests/t.py": 3_000, "tests/u.py": 6_000}, 98_400) == {
        "pkg/a.py", "pkg/c.py", "pkg/d.py", "tests/t.py"}
    _snap, runtime, capture = _exception_world()
    runtime._scoped_required_checks = frozenset()
    runtime._scoped_required_named = tuple(sizes)
    snap = _snapshot([_slot(path, "#" * (size - 1) + "\n", number) for number, (path, size)
                      in enumerate(sizes.items(), 1)], byte_cap=98_400)

    def trial(room):
        def price(candidate):
            shown = sum(len(slot.payload) for slot in candidate.sources)
            row = {"slot_id": "message:7", "kind": "message", "role": "tool", "original_bytes": 90_000,
                   "retained_bytes": min(90_000, room - shown)}
            return "ok", [row], ()
        return price

    def whole(room):
        narrowed, _ = narrow(runtime, capture, snap, snap, trial(room),
                             is_blocked=lambda value: value == "blocked", task_text="")
        return {slot.identity.path for slot in narrowed.sources}

    # The larger file goes in while the reply keeps more text than that file needs.
    assert whole(80_000) == set(sizes)
    assert whole(14_000) == set(sizes) - {"pkg/big.py"}
