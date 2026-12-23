"""A file change must not shrink the requests that follow it.

A page read before the change can never be shown whole again. That one stale page used to take the
room for required source away from the whole request, for the rest of the run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from _journal import measurement_events
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored, sandbox_test_python
from test_task_text_first import _lines, _module, _task
from test_working_set_render import snapshot, source

from stateframe.scripted_endpoint import Script, serve
from _separate_runs import separate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
ROOM = 328_104  # bytes a hosted request may use for required source
STALE = "These bytes are stale since your edit; re-read current source if needed."
OLD, NEW = "sha256:" + "1" * 64, "sha256:" + "2" * 64


# ---- which pages decide the room (pure) ----

def _wide_attempt(page_state: str, current: str):
    """One required whole file at its current revision, beside a page read at revision OLD."""
    from kernel_working_set_omission import prepare_omission
    from kernel_working_set_prepare import Measurement

    text = "current = 1\n" * 400
    whole = replace(source("whole", text, revision=current, state="CLOSURE"), kind="task_source")
    page = replace(source("page", "old = 0\n" * 400, revision=OLD, state=page_state, ordinal=2),
                   previous_mode="D" if page_state == "DEGRADED" else "F", capture_ids=("read-1",))
    frozen = replace(snapshot(whole, page, current_revisions=(("a.py", current),)),
                     source_first=True, hero_source_evidence=True, byte_cap=2_500)
    result, dropped, _suffix = prepare_omission(
        frozen, measure=lambda wire: Measurement(len(wire) // 4, 0, "calibrated_bytes"),
        frame_index=None, newest_suffix=(), original_task=None,
        floor_exception=(100_000, 60_000), exchange_in_exception=True, keep_task=True)
    return frozen, result, dropped


def test_a_stale_page_does_not_decide_the_room_and_is_never_sent_as_text():
    from kernel_working_set_omission import request_loss
    from kernel_working_set_prepare import PreparedCandidate
    from kernel_working_set_proof import verify_certificate

    frozen, result, dropped = _wide_attempt("RESIDENT", NEW)

    assert isinstance(result, PreparedCandidate)
    assert verify_certificate(result.wire, result.rendered.certificate)
    contents = [str(row["content"]) for row in json.loads(result.wire)["messages"]]
    # The current file once, the notice for the old read once, and no old text.
    assert sum("current = 1\n" * 400 in text for text in contents) == 1
    assert sum(text.count(STALE) for text in contents) == 1
    assert not any("old = 0" in text for text in contents)
    assert not request_loss(frozen, dropped).harmful


def test_a_current_page_that_cannot_be_whole_still_counts_as_a_lost_reply():
    from kernel_working_set_omission import request_loss
    from kernel_working_set_prepare import PreparedCandidate

    # An earlier request had to cut this page. Its file has not changed since.
    frozen, result, dropped = _wide_attempt("DEGRADED", OLD)

    loss = request_loss(frozen, dropped)
    assert not isinstance(result, PreparedCandidate) or loss.starved == 1


def test_the_disk_decides_whether_an_earlier_read_is_current(tmp_path):
    from types import SimpleNamespace

    from kernel_working_set_windows import ABSENT_REVISION, disk_revision

    runtime = SimpleNamespace(owner=SimpleNamespace(root=tmp_path))
    (tmp_path / "a.py").write_text("one\n", encoding="utf-8")
    first = disk_revision(runtime, "a.py")
    assert first == "sha256:" + hashlib.sha256(b"one\n").hexdigest()
    (tmp_path / "a.py").write_text("two\n", encoding="utf-8")
    assert disk_revision(runtime, "a.py") not in {first, None, ABSENT_REVISION}
    (tmp_path / "a.py").unlink()
    assert disk_revision(runtime, "a.py") == ABSENT_REVISION
    # What the host cannot judge keeps the revision the read recorded.
    (tmp_path / "raw.bin").write_bytes(b"\xff\xfe")
    for path in ("raw.bin", "@stateframe-task-1", "../outside.py", "/etc/hosts"):
        assert disk_revision(runtime, path) is None
    assert disk_revision(SimpleNamespace(owner=None), "a.py") is None


# ---- a complete run over a mid-size repository ----

MODULES = [f"app/mod{index:03d}.py" for index in range(10)]  # with the two below, the 12 files a scope may hold
SIZE = 16_000
READ_THEN_CHANGED, READ_THEN_DELETED = [MODULES[1], MODULES[3]], MODULES[5]
MARKER = "# changed by the shell"
SHELL = " && ".join([f"printf '\\n{MARKER}\\n' >> {path}" for path in READ_THEN_CHANGED] + [f"rm {READ_THEN_DELETED}"])


def _step(tool, **arguments):
    return {"tool": tool, "arguments": arguments, "required": False}


STEPS = [
    *(_step("read", path=path) for path in [*READ_THEN_CHANGED, READ_THEN_DELETED, "app/answer.py"]),
    _step("shell", command=SHELL),
    _step("str_replace", path="app/answer.py", old_str="return 1", new_str="return 3"),
    _step("run_tests", target="tests/test_answer.py"),
    _step("str_replace", path="app/answer.py", old_str="return 3", new_str="return 2"),
    _step("read", path=MODULES[2]),
    _step("done", summary="answer returns 2"),
]


def _repository(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app/__init__.py").write_text('"""Helpers."""\n', encoding="utf-8")
    (repo / "app/answer.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    # About 160 KB: over the ordinary ceiling, inside the room for required source.
    for index, path in enumerate(MODULES):
        (repo / path).write_text(_module(index, SIZE), encoding="utf-8")
    (repo / "tests/test_answer.py").write_text(
        "from app.answer import answer\n\n\ndef test_answer():\n    assert answer() == 2\n", encoding="utf-8")
    return repo


def _texts(body) -> list[str]:
    return [row["content"] for row in body["messages"] if isinstance(row.get("content"), str)]


@pytest.mark.host_sandbox
def test_requests_after_shell_changes_and_edits_keep_every_whole_file(tmp_path):
    repo, run_dir, task = _repository(tmp_path), tmp_path / "run", _task(2_300)
    (tmp_path / "task.md").write_text(task, encoding="utf-8")
    script = Script({"model": "scripted", "slots": [262_144], "steps": STEPS})
    server = serve(script)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    try:
        with sandbox_test_python(sys.executable) as python:
            completed = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
                 "--task", f"@{tmp_path / 'task.md'}", "--profile", "hosted", "--shell", "standard",
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                 "--run-dir", str(run_dir), "--test-python", python, "--check", "tests/test_answer.py",
                 "--max-turns", "12", "--no-run-environment", "--quiet"],
                env=environment, run_dir=run_dir, expected_seconds=scaled(1200))
    finally:
        server.shutdown()
        server.server_close()

    wires = [path.read_bytes() for path in sorted((run_dir / "wire").glob("*.request.json"))]
    wires = [wire for wire in wires if b"[StateFrame]\\n" in wire]
    assert wires, completed.stdout[-2000:] + completed.stderr[-4000:]
    measured = {row["body_sha256"]: row for row in measurement_events(run_dir)
                if row["kind"] == "working_set_capacity"}
    called, notices, changed = set(), 0, 0
    for number, wire in enumerate(wires):
        body = json.loads(wire)
        row = measured[hashlib.sha256(wire).hexdigest()]
        assert 0 < row["prompt_tokens"] <= row["prompt_limit"] and len(wire) <= ROOM, number
        called |= {call["function"]["name"] for message in body["messages"]
                   for call in message.get("tool_calls") or ()}
        texts = _texts(body)
        joined = "\n".join(texts)
        assert [line for line in _lines(task) if line not in joined] == [], number
        # The command itself holds no line break before the marker; the changed file does.
        after = changed or f"\n{MARKER}\n" in joined
        for index, path in enumerate(MODULES):
            text = _module(index, SIZE)
            copies = [row for row in texts if f"def helper_{index}_0(value):" in row]
            if after and path == READ_THEN_DELETED:
                assert not copies, (number, path)
                continue
            # The complete current text, from a source panel or from the read that just returned it.
            if after and path in READ_THEN_CHANGED:
                text += f"\n{MARKER}\n"
                assert all(MARKER in row for row in copies), (number, path)
            assert any(text in row for row in copies), (number, path)
        assert any(f"def answer():\n    return {value}\n" in joined for value in (1, 2, 3)), number
        notices += sum(row.count(STALE) for row in texts)
        changed += bool(after)
    assert changed >= 4, "the changes never reached the later requests"
    assert notices >= len(READ_THEN_CHANGED)
    assert {"read", "shell", "run_tests"} <= called
    last = [row for row in _texts(json.loads(wires[-1])) if "def answer():" in row]
    assert last and all("return 2" in row for row in last)
