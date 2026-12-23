"""A project far larger than a request starts, is solved and is delivered; the size limit is exact."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from _journal import measurement_events
from _narrowed_request import (
    listed_as_left_out,
    solver_bodies,
)
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored, sandbox_test_python
from test_task_text_first import (
    REQUIRED_SOURCE_BYTES,
    _lines,
    _module,
    _run,
    _task,
    _text,
    _wire_size,
)

from stateframe.scripted_endpoint import Script, serve
from stateframe.workcopy import create
from _separate_runs import separate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"r2hc3": 65_536, "hosted": 262_144}
TEST = "from app.answer import answer\n\n\ndef test_answer():\n    assert answer() == 2\n"


def _project(folder: Path, modules: list[int], *, test_size: int = 0) -> Path:
    (folder / "app").mkdir(parents=True)
    (folder / "tests").mkdir()
    (folder / "app/__init__.py").write_text("", encoding="utf-8")
    (folder / "app/answer.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    for index, size in enumerate(modules):
        (folder / f"app/mod{index:03d}.py").write_text(_module(index, size), encoding="utf-8")
    test, number = TEST, 0
    while len(test) < test_size:
        # Few large tests: each one is pinned at the start by reading the whole file again.
        rows = "".join(f"        ({row}, 'case {number}-{row}'),\n" for row in range(400))
        test += f"\n\ndef test_table_{number}():\n    rows = [\n{rows}    ]\n    assert len(rows) == 400\n"
        number += 1
    (folder / "tests/test_answer.py").write_text(test, encoding="utf-8")
    return folder


def _solve(tmp_path: Path, repo: Path, profile: str, task: str, steps: list[dict],
           flags: tuple[str, ...] = ()):
    """A complete run with delivery: the sent solver requests, the summary, the events, the output."""
    run_dir = tmp_path / "run"
    (tmp_path / "task.md").write_text(task, encoding="utf-8")
    script = Script({"model": "scripted", "slots": [PROFILES[profile]], "steps": steps})
    server = serve(script)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    try:
        with sandbox_test_python(sys.executable) as python:
            completed = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
                 "--task", f"@{tmp_path / 'task.md'}", "--profile", profile,
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                 "--run-dir", str(run_dir), "--test-python", python, "--check", "tests/test_answer.py",
                 "--max-turns", "10", "--no-run-environment", "--in-place", "--quiet", *flags],
                env=environment, run_dir=run_dir, expected_seconds=scaled(1200))
    finally:
        server.shutdown()
        server.server_close()
    output = completed.stdout[-2000:] + completed.stderr[-4000:]
    wires = [path.read_bytes() for path in sorted((run_dir / "wire").glob("*.request.json"))]
    pairs = [(wire, body) for wire in wires for body in solver_bodies([json.loads(wire)])]
    assert len(pairs) >= 3, output
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert completed.returncode == 0 and summary["succeeded"] is True, output
    assert summary["files_changed"] == ["app/answer.py"]
    assert (repo / "app/answer.py").read_text(encoding="utf-8") == "def answer():\n    return 2\n"
    measured = {event["body_sha256"]: event for event in measurement_events(run_dir)
                if event.get("kind") == "working_set_capacity"}
    for number, (wire, body) in enumerate(pairs):
        text = _text(body)
        assert [line for line in _lines(task) if line not in text] == [], number
        assert "[Task continuation]" not in text
        size = measured[hashlib.sha256(wire).hexdigest()]
        assert 0 < size["prompt_tokens"] <= size["prompt_limit"] and len(wire) <= REQUIRED_SOURCE_BYTES
    return pairs


STEPS = [
    {"tool": "read", "arguments": {"path": "app/mod001.py"}},
    {"tool": "str_replace", "arguments": {"path": "app/answer.py", "old_str": "return 1", "new_str": "return 2"}},
    *({"tool": tool, "arguments": arguments, "required": False} for tool, arguments in (
        ("run_tests", {"target": "tests/test_answer.py"}),
        ("done", {"summary": "answer returns 2"}), ("done", {"summary": "answer returns 2"}))),
]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("page", [24_000, 200_000], ids=["page that fits", "page that is cut"])
def test_a_project_larger_than_the_request_is_solved_and_delivered(tmp_path, profile, page):
    # 600 KB of modules and a 350 KB test file: the test file alone is above every request limit.
    repo = _project(tmp_path / "repo", [24_000, page, *[24_000] * 23], test_size=350_000)
    pairs = _solve(tmp_path, repo, profile, _task(2_300), STEPS)
    for _wire, body in pairs:
        assert "def answer():\n    return " in _text(body)
        assert listed_as_left_out(body, "tests/test_answer.py")
    replies = [str(row["content"]) for _, body in pairs for row in body["messages"] if row["role"] == "tool"]
    assert any("def helper_1_0(value):" in reply for reply in replies), "the read returned nothing useful"


@pytest.mark.host_sandbox
@pytest.mark.parametrize("profile", PROFILES)
def test_a_loaded_skill_stays_in_the_requests_of_a_large_project(tmp_path, profile):
    body = "Keep the public names in app.py unchanged.\n" * 60
    skill = tmp_path / "keep-names"
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\nname: keep-names\ndescription: Rules for names.\n---\n{body}",
                                    encoding="utf-8")
    repo = _project(tmp_path / "repo", [24_000] * 25)
    pairs = _solve(tmp_path, repo, profile, _task(2_300),
                   [{"tool": "skill_load", "arguments": {"name": "keep-names"}}, *STEPS], ("--skill", str(skill)))
    texts = [_text(request) for _wire, request in pairs]
    assert body.strip() not in texts[0] and len(texts) >= 4
    assert [number for number, text in enumerate(texts[1:], 1) if body.strip() not in text] == []


@pytest.mark.host_sandbox
@pytest.mark.parametrize("size", [53_000, 75_000, 97_000])
@pytest.mark.parametrize("profile", PROFILES)
def test_a_small_project_has_the_whole_task_in_every_request(tmp_path, profile, size):
    """These sizes used to start, and to show the model only the first kilobyte of its task."""
    repo = _project(tmp_path / "repo", [size // 6] * 6)
    pairs = _solve(tmp_path, repo, profile, _task(4_000), STEPS)
    whole = []
    for _wire, body in pairs:
        text = _text(body)
        shown = [_module(index, size // 6) in text for index in range(6)]
        listed = [listed_as_left_out(body, f"app/mod{index:03d}.py") for index in range(6)]
        assert all(one or other for one, other in zip(shown, listed)), "a missing file is not named"
        whole.append(sum(shown))
    print("SHOWN", profile, size, whole, [len(wire) for wire, _body in pairs])
    # The smaller window of the local profile leaves files out before it cuts the task.
    assert min(whole) == 6 if profile == "hosted" else min(whole) >= 1


# 40,000 tokens at 2.46 bytes per token: the ceiling of an ordinary request without a tokenizer.
ORDINARY_BYTES = 98_400
SIZE = 20_000


def _first_request(tmp_path, monkeypatch, name: str, modules: int, padding: int):
    """The first request for a project whose last module ends in `padding` comment characters."""
    folder = tmp_path / name
    repo = _project(folder / "repo", [SIZE] * modules)
    with (repo / f"app/mod{modules - 1:03d}.py").open("a", encoding="utf-8") as stream:
        stream.write("#" * padding + "\n")
    _outcome, events, requests, _captures, _wires = _run(
        folder, monkeypatch, create(repo, folder / "copy"), _task(2_300))
    assert requests and not [event for event in events if event.get("kind") == "working_set_blocked"]
    return requests[0]


@pytest.mark.parametrize(("modules", "probe", "limit"), [
    (2, 12_000, ORDINARY_BYTES), (10, 20_000, REQUIRED_SOURCE_BYTES),
], ids=["ordinary ceiling", "room for required source"])
def test_just_below_at_and_just_above_each_limit(tmp_path, monkeypatch, modules, probe, limit):
    task = _task(2_300)

    def whole_files(name, padding):
        request = _first_request(tmp_path, monkeypatch, name, modules, padding)
        text = _text(request)
        assert _wire_size(request) <= REQUIRED_SOURCE_BYTES
        assert [line for line in _lines(task) if line not in text] == []
        assert "def answer():\n    return 1\n" in text
        shown = [(_module(index, SIZE) + ("#" * padding + "\n" if index == modules - 1 else "")) in text
                 for index in range(modules)]
        listed = [f"- app/mod{index:03d}.py (" in text for index in range(modules)]
        assert all(one != other for one, other in zip(shown, listed)), "each file is whole or listed, never cut"
        return all(shown), _wire_size(request)

    every, size = whole_files("probe", probe)
    assert every and size < limit, size
    room = probe + limit - size
    # Optional host text gives way first, so a request can be a little smaller than the limit.
    below, at, above = (whole_files(f"at{offset}", room + offset) for offset in (-1, 0, 1))
    beyond = whole_files("beyond", room + SIZE)
    print("BOUNDARY", limit, size, room, below, at, above, beyond)
    assert below[0] and at[0] and max(below[1], at[1]) <= limit
    if limit == ORDINARY_BYTES:
        # Required source may use the wider room, so every file stays whole above this limit.
        assert above[0] and beyond[0] and beyond[1] > limit
    else:
        assert not beyond[0]
