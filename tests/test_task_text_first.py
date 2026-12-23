"""The user's whole task and the reply the model asked for come before whole source files.

A tight request used to show the first kilobyte of the task and answer the read it asked for with
one character, so the model asked again until the run ended.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from test_frame_ceiling_floor_tokenizerless import _bind_request_byte_limits
from test_scoped_required import _kinds, _profile, _real_row
from test_turn_rebuild_fresh_allocation import _run_live_turn

from stateframe.workcopy import create
from _separate_runs import separate_runs  # noqa: F401

# The most a request may weigh for required source with a 262,144-token context: the 133,376-token
# prompt budget at 2.46 bytes per token. Stated here so a changed limit fails a test.
REQUIRED_SOURCE_BYTES = 328_104
FIRST = "Fix `answer` in app/answer.py so it returns 2."


def _task(size: int, *, multibyte: bool = False, repeat: int = 1) -> str:
    rule = ("- Règle {0:04d}: garder « l'aide {0} » 日本語のテキスト exactement comme avant ✓."
            if multibyte else
            "- Rule {0:04d}: keep the documented behaviour of helper {0} exactly as it is today.")
    lines = [FIRST, ""]
    total = len(FIRST) + 2
    while total < size:
        lines.append(" ".join([rule.format(len(lines))] * repeat))
        total += len(lines[-1].encode()) + 1
    return "\n".join(lines) + "\n"


def _lines(task: str) -> list[str]:
    return [line for line in task.splitlines() if line.strip()]


def _module(index: int, size: int) -> str:
    parts, total, number = [], 0, 0
    while total < size:
        parts.append(f"def helper_{index}_{number}(value):\n"
                     f'    """Return the value shifted for helper number {number}."""\n'
                     f"    return value + {number}\n\n\n")
        total += len(parts[-1])
        number += 1
    return "".join(parts)


def _repo(tmp: Path, source: int, files: int, *, test_size: int = 0):
    repo = tmp / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app/__init__.py").write_text("", encoding="utf-8")
    (repo / "app/answer.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    for index in range(files):
        (repo / f"app/mod{index:03d}.py").write_text(_module(index, source // files), encoding="utf-8")
    test = ("from app.answer import answer\n\n\ndef test_answer():\n    assert answer() == 2\n")
    number = 0
    while len(test) < test_size:
        test += f"\n\ndef test_extra_{number}():\n    assert answer() + {number} == {number} + answer()\n"
        number += 1
    (repo / "tests/test_answer.py").write_text(test, encoding="utf-8")
    return create(repo, tmp / "copy")


def _run(tmp, patch, work, task, *, context=262_144, tokenize=False, steps=None, turns=1):
    _profile(patch)
    _real_row(patch)
    patch.setenv("STATEFRAME_CONTEXT_TOKENS", str(context))
    _bind_request_byte_limits(patch)
    import kernel_request_kind

    patch.setattr(kernel_request_kind, "guard_physical_send", lambda *a, **k: None)
    outcome, events, requests, captures, wires = _run_live_turn(
        tmp, patch, work, task_id="task", task_text=task, slots=[context], tokenize=tokenize,
        script_steps=steps or [{"tool": "done", "arguments": {}}], max_steps=turns, stop_after=None)
    # The host's own side calls (requirement extraction) are not solver requests.
    solver = [request for request in requests if "[StateFrame]\n" in _text(request)]
    return outcome, events, solver, captures, wires


def _task_message(request) -> str:
    return next(row["content"] for row in request["messages"] if row["role"] == "user")


def _text(request) -> str:
    return "\n".join(row.get("content") or "" for row in request["messages"])


def _wire_size(request) -> int:
    return len(json.dumps(request).encode())


@pytest.mark.parametrize("tokenize", [False, True], ids=["estimated", "counted"])
@pytest.mark.parametrize("source", [90_000, 175_000, 300_000])
@pytest.mark.parametrize("size", [1_100, 1_500, 2_300, 6_000])
def test_every_task_line_is_in_the_first_request(tmp_path, monkeypatch, size, source, tokenize):
    task = _task(size)
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _repo(tmp_path, source, 6), task, tokenize=tokenize)

    assert requests and not _kinds(events, "working_set_blocked")
    shown = _task_message(requests[0]).splitlines()
    assert [line for line in _lines(task) if line not in shown and "Task: " + line not in shown] == []
    assert _wire_size(requests[0]) <= REQUIRED_SOURCE_BYTES
    # The file the task names is shown whole; every other file is shown whole or listed by name.
    text = _text(requests[0])
    assert "def answer():\n    return 1\n" in text
    for index in range(6):
        path = f"app/mod{index:03d}.py"
        assert _module(index, source // 6) in text or f"- {path} (" in text


@pytest.mark.parametrize("large", [False, True], ids=["page that fits", "page that is cut"])
def test_a_read_comes_back_whole_beside_whole_source_files(tmp_path, monkeypatch, large):
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _repo(tmp_path, 200_000, 2) if large else _repo(tmp_path, 90_000, 6),
        _task(2_300), turns=2, context=65_536 if large else 262_144,
        steps=[{"tool": "read", "arguments": {"path": "app/mod001.py"}},
               {"tool": "done", "arguments": {}}])

    assert len(requests) >= 2 and not _kinds(events, "working_set_blocked")
    assert "def answer():\n    return 1\n" in _text(requests[1])
    assert large or "[Source read degraded for request size]" not in _text(requests[1])
    assert _module(1, 15_000) in _text(requests[1])
    assert all(line in _task_message(requests[1]) for line in _lines(_task(2_300)))


# ---- sizes that used to stop the run ----

CASES = {
    "one huge test file": {"source": 150_000, "files": 6, "test_size": 350_000},
    "one huge product file": {"source": 600_000, "files": 1},
    "500 KB": {"source": 500_000, "files": 25},
    "1 MB of small files": {"source": 1_000_000, "files": 150},
    "3 MB": {"source": 3_000_000, "files": 120},
}


@pytest.mark.parametrize("named", [True, False], ids=["names a file", "names no file"])
@pytest.mark.parametrize("case", CASES)
def test_a_repository_larger_than_the_request_still_gets_one(tmp_path, monkeypatch, case, named):
    task = _task(1_500) if named else "The answer is off by one. Make the public test pass."
    _outcome, events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _repo(tmp_path, **CASES[case]), task)

    assert requests, [(e.get("kind"), e.get("reason_code")) for e in events][-8:]
    assert not _kinds(events, "working_set_blocked")
    assert _wire_size(requests[0]) <= REQUIRED_SOURCE_BYTES
    text = _text(requests[0])
    assert all(line in text for line in _lines(task))
    assert "def answer():\n    return 1\n" in text
    selected = _kinds(events, "scoped_required_selected")[-1]
    left = [*selected["navigable"], *selected.get("checks_not_shown", ())]
    assert left and "[Scoped source index]" in text
    named_rows = re.findall(r"^- (\S+) \(\d+ bytes\)$", text, re.MULTILINE)
    more = sum(int(n) for n in re.findall(r"^- and (\d+) more ", text, re.MULTILINE))
    assert set(named_rows) <= set(left) and len(named_rows) + more == len(left)


# ---- a task that is too long on its own ----

def _follow(patch, task_reads):
    """Let the scripted model follow the task's page route to its end."""
    from stateframe.scripted_endpoint import Script

    real = Script.next_call

    def next_call(self, offered):
        rows = self.requests[-1]["messages"]
        route = re.search(r'\[Task continuation\].*read\(path="([^"]+)"\)',
                          _task_message(self.requests[-1]), re.DOTALL)
        if route is None or "read" not in offered:
            return real(self, offered)
        if not task_reads:
            task_reads.append("")
            return {"tool": "read", "arguments": {"path": route.group(1)}}
        reply = [row["content"] for row in rows if row["role"] == "tool"][-1]
        if not reply.startswith("[Task page]"):
            return {"tool": "done", "arguments": {}}
        task_reads.append(reply)
        cursor = re.search(r"read1:[0-9a-f]{64}:\d+:\d+", reply)
        if cursor is None:
            return {"tool": "done", "arguments": {}}
        return {"tool": "read", "arguments": {"path": route.group(1), "cursor": cursor.group(0)}}

    patch.setattr(Script, "next_call", next_call)


@pytest.mark.parametrize("multibyte", [False, True], ids=["ascii", "multibyte"])
def test_a_task_too_long_for_one_request_is_paged_to_its_end(tmp_path, monkeypatch, multibyte):
    # Long lines keep the number of separate requirements, and so the time per turn, small.
    task = _task(130_000, multibyte=multibyte, repeat=12)
    replies: list[str] = []
    _follow(monkeypatch, replies)
    _outcome, _events, requests, _captures, _wires = _run(
        tmp_path, monkeypatch, _repo(tmp_path, 90_000, 6), task, context=65_536, turns=14)

    assert "[Task continuation]" in _task_message(requests[0])
    pages = replies[1:]
    cursors = [match.group(0) for page in pages
               if (match := re.search(r"read1:[0-9a-f]{64}:\d+:\d+", page))]
    assert len(cursors) == len(set(cursors)) == len(pages) - 1, "every read must advance to the end"
    assert all(len(page.encode()) >= 2_000 for page in pages[:-1])
    text = _task_message(requests[0]) + "\n".join(pages)
    missing = [line for line in _lines(task) if line not in text]
    # A line may be split by a page edge; its two halves are then on neighbouring pages.
    assert len(missing) <= len(pages)
    assert "\ufffd" not in text
    # The last page can hold only the host listing that follows the task.
    assert _lines(task)[-1] in "\n".join(pages[-2:])


# ---- the loss measure and the order of what gives way (pure) ----

def test_request_loss_reads_task_replies_and_other_text_apart():
    from kernel_working_set_omission import request_loss
    from test_scoped_required import _slot, _snapshot

    body = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "t" * 1_100}]}
    from dataclasses import replace

    page = replace(_slot("a.py", "x = 1\n" * 1_000, 1), kind="context", capture_ids=("c",),
                   state="DUE")
    snapshot = replace(_snapshot([page]), fixed_body=json.dumps(body).encode())

    def row(slot, kind, size, kept, **extra):
        return {"slot_id": slot, "kind": kind, "original_bytes": size, "retained_bytes": kept, **extra}

    loss = request_loss(snapshot, [row("message:1", "message", 1_130, 1_197, role="user"),
                                   row(page.key, "source", 6_000, 1),
                                   row("message:5", "message", 50, 0, role="user")])
    assert loss.task_cut and loss.starved == 1 and loss.reply_bytes == 5_999
    assert loss.other_bytes == 50 and loss.harmful
    useful = request_loss(snapshot, [row(page.key, "source", 6_000, 3_000)])
    assert not useful.harmful and useful.reply_bytes == 3_000
    assert not request_loss(snapshot, []).harmful
    # A page head holds every word of a short task; only the host's listing moves to the page.
    short = replace(snapshot, fixed_body=json.dumps(
        {"messages": [body["messages"][0], {"role": "user", "content": "t" * 600}]}).encode())
    assert not request_loss(short, [row("message:1", "message", 620, 1_197, role="user")]).harmful
