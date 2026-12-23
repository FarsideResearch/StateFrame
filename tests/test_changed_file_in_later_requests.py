"""In a project that does not fit, a file the model works with is shown with its current text after it changed."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from _narrowed_request import message_texts, solver_bodies
from _stateframe_home import isolated_stateframe_home
from _timeouts import scaled
from engine_run import run_monitored, sandbox_test_python
from test_task_text_first import _module

from stateframe.scripted_endpoint import Script, serve
from _separate_runs import separate_runs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SMALL, SECOND, LARGE = "app/zz_rates.py", "app/zy_limits.py", "app/zx_large.py"
OLD, NEW, FORMATTED = "RATE_LIMIT = 1111", "RATE_LIMIT = 2222", "RATE_LIMIT  =  2222"
END = "LAST_LINE_OF_THE_FILE = True"
TEXT = "\n".join([OLD, *(f"STEP_{index:03d} = {index}" for index in range(200)), END]) + "\n"
FORMATTER = {"name": "fmt", "event": "post_tool", "tools": ["str_replace"], "changed": True, "writes": "changed",
             "argv": [sys.executable, "-c",
                      ("import pathlib,sys;p=pathlib.Path(sys.argv[1]);"
                       f"p.write_text(p.read_text().replace({NEW!r},{FORMATTED!r}))"), "{paths}"]}


def _read(path: str) -> dict:
    return {"tool": "read", "arguments": {"path": path, "max_lines": 400, "max_chars": 9000}}


def _edit(path: str) -> dict:
    return {"tool": "str_replace", "arguments": {"path": path, "old_str": OLD, "new_str": NEW}}


# The steps, the hook, and what the request after the last change shows whole and lists as changed.
CASES = {
    "edit tool": ([_read(SMALL), _edit(SMALL)], None, [SMALL]),
    "formatter hook": ([_read(SMALL), _edit(SMALL)], FORMATTER, [SMALL]),
    # The command changes every file. Only the one the model has read goes to the front.
    "shell": ([_read(SMALL), {"tool": "shell", "arguments": {
        "command": f"sed -i 's/{OLD}/{NEW}/; $a # formatted' app/*.py"}}], None, [SMALL]),
    # The large file needs the wider room for required source; the small one stays beside it.
    "large file": ([_read(SMALL), _edit(SMALL), _read(LARGE), _edit(LARGE)], None, [SMALL, LARGE]),
}


def _run(tmp_path: Path, steps: list[dict], hook: dict | None) -> list[dict]:
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    files = {"app/__init__.py": "", "app/answer.py": "def answer():\n    return 1\n", SMALL: TEXT, SECOND: TEXT,
             LARGE: TEXT + _module(99, 100_000),
             "tests/test_answer.py":
                 "from app.answer import answer\n\n\ndef test_answer():\n    assert answer() == 1\n",
             **{f"app/mod{index:03d}.py": _module(index, 16_000) for index in range(32)}}
    for path, text in files.items():
        (repo / path).write_text(text, encoding="utf-8")
    hooks, run_dir = tmp_path / "hooks.json", tmp_path / "run"
    hooks.write_text(json.dumps({"schema": "stateframe-hooks/1", "hooks": [hook] if hook else []}), encoding="utf-8")
    done = {"tool": "done", "arguments": {"summary": "limit changed"}, "required": False}
    script = Script({"model": "scripted", "slots": [65_536], "tokenize": {"mode": "ok"},
                     "steps": [*steps, {"tool": "read", "arguments": {"path": "app/answer.py"}}, done, done]})
    server = serve(script)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("STATEFRAME_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), STATEFRAME_HOME=isolated_stateframe_home())
    try:
        with sandbox_test_python(sys.executable) as python:
            completed = run_monitored(
                [sys.executable, "-m", "stateframe", "run", "--repo", str(repo),
                 "--task", "Raise the rate limit to 2222.", "--profile", "r2hc3",
                 "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--model", "scripted",
                 "--run-dir", str(run_dir), "--test-python", python, "--check", "tests/test_answer.py",
                 "--max-turns", "10", "--no-run-environment", *(["--hooks", str(hooks)] if hook else []), "--quiet"],
                env=environment, run_dir=run_dir, expected_seconds=scaled(600))
    finally:
        server.shutdown()
        server.server_close()
    wires = sorted((run_dir / "wire").glob("*.request.json"))
    bodies = solver_bodies([json.loads(path.read_bytes()) for path in wires])
    assert len(bodies) > len(steps) + 1, completed.stderr[-2000:]
    return bodies


def _shown(body: dict, path: str) -> list[str]:
    return [text for text in message_texts(body)
            if text.startswith((f"[Current source: {path}]", f"[read page] path={path} "))]


@pytest.mark.host_sandbox
@pytest.mark.parametrize("case", CASES)
def test_a_changed_file_is_shown_with_its_current_text(tmp_path, case):
    steps, hook, whole = CASES[case]
    bodies = _run(tmp_path, steps, hook)

    first = "\n".join(message_texts(bodies[0]))
    assert all(f"- {path} (" in first for path in (SMALL, SECOND, LARGE)), "the project was meant not to fit"
    for body in bodies[len(steps):]:
        for path in whole:
            text, = _shown(body, path)
            assert (FORMATTED if hook else NEW) in text and END in text and OLD not in text
        assert not any(OLD in text for path in (SMALL, LARGE) for text in _shown(body, path))
